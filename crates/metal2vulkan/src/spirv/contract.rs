//! A `float` multiply fused into the addition it feeds, as a Mac's GPU compiler fuses one (juicebox).
//!
//! Measured black-box against a Mac VM (juicebox's `tools/gpu-precision`): Metal on a Mac computes a
//! `float` `a * b + c` whose multiply and add both carry `contract` (an undecorated SPIR-V pair here,
//! [`Contraction::Allowed`]) as one fused multiply-add, rounded once; a device's compiler may fuse it
//! too, or not (lavapipe's does not). This pass fuses it explicitly: an `OpFAdd` of 32-bit floats
//! (scalar or vector) whose first operand, or else its second, is an `OpFMul` of the same type, both
//! [`Contraction::Allowed`], the multiply read only there and defined earlier in the same block,
//! becomes `GLSL.std.450 Fma` of the multiply's operands and the other addend: the order LLVM's
//! combiner fuses in (its first operand first). An `OpFSub` likewise: `a*b - c` as `fma(a, b, -c)` and
//! `c - a*b` as `fma(-a, b, c)`, a negation (exact) added before it. The multiply, now unread, leaves the module
//! (`spirv::dead`). `half` arithmetic is left as it is: a Mac fuses a `half` `a * b + c` in one form
//! measured and not in another, which is not settled.

use std::collections::HashMap;

use crate::budget::Meter;
use crate::error::{Error, InternalError, InternalKind};
use crate::spirv::ids::{BlockId, Value};
use crate::spirv::ir::{BinOp, Contraction, GlslOp, Inst, InstNode, Type, TypedModule, UnOp, ValueDef, ValueOrigin};

fn invariant(detail: &str) -> Error {
    Error::Internal(InternalError::new(InternalKind::Invariant, detail))
}

/// Whether `v` is a 32-bit float scalar or vector in `m`.
fn is_f32(m: &TypedModule, v: Value) -> bool {
    let Some(def) = m.values.get(v.index()) else {
        return false;
    };
    match m.types.get(def.ty) {
        Ok(Type::Float { width: 32 }) => true,
        Ok(Type::Vector { elem, .. }) => matches!(m.types.get(*elem), Ok(Type::Float { width: 32 })),
        _ => false,
    }
}

/// Fuses `m`'s eligible multiply-add pairs (the module docs); answers how many.
pub fn contract(m: &mut TypedModule, meter: &mut Meter) -> Result<usize, Error> {
    // how many times each value is read, by any instruction, phi or terminator
    let mut reads: HashMap<Value, u32> = HashMap::new();
    for b in &m.blocks {
        for phi in &b.phis {
            for (v, _) in &phi.incoming {
                *reads.entry(*v).or_default() += 1;
            }
        }
        for n in &b.insts {
            n.inst.for_each_value(|v| *reads.entry(v).or_default() += 1);
        }
        b.term.for_each_value(|v| *reads.entry(v).or_default() += 1);
    }
    let mut fused = 0usize;
    for bi in 0..m.blocks.len() {
        // the block's contractable 32-bit multiplies read once: result -> operands
        let mut muls: HashMap<Value, (Value, Value)> = HashMap::new();
        let insts = std::mem::take(&mut m.blocks[bi].insts);
        let mut out = Vec::with_capacity(insts.len());
        for node in insts {
            let Some(result) = node.result else {
                out.push(node);
                continue;
            };
            match node.inst {
                Inst::Binary { op: BinOp::FMul, a, b, contract: Contraction::Allowed }
                    if reads.get(&result) == Some(&1) && is_f32(m, result) =>
                {
                    muls.insert(result, (a, b));
                    out.push(node);
                }
                Inst::Binary { op: op @ (BinOp::FAdd | BinOp::FSub), a, b, contract: Contraction::Allowed }
                    if is_f32(m, result) =>
                {
                    // (LLVM's combiner's order: the first operand's multiply first)
                    let args = match (op, muls.get(&a).copied(), muls.get(&b).copied()) {
                        // a*b + c, c + a*b
                        (BinOp::FAdd, Some((x, y)), _) => Some((a, [Some(x), Some(y)], b, false, false)),
                        (BinOp::FAdd, None, Some((x, y))) => Some((b, [Some(x), Some(y)], a, false, false)),
                        // a*b - c = fma(a, b, -c); c - a*b = fma(-a, b, c)
                        (BinOp::FSub, Some((x, y)), _) => Some((a, [Some(x), Some(y)], b, false, true)),
                        (BinOp::FSub, None, Some((x, y))) => Some((b, [Some(x), Some(y)], a, true, false)),
                        _ => None,
                    };
                    let Some((mul, [Some(x), Some(y)], addend, negate_x, negate_addend)) = args else {
                        out.push(node);
                        continue;
                    };
                    muls.remove(&mul);
                    let mut negated = |v: Value, out: &mut Vec<InstNode>| -> Result<Value, Error> {
                        let ty = m.values[v.index()].ty;
                        let n = Value::new(u32::try_from(m.values.len()).map_err(|_| invariant("value ids"))?);
                        m.values.push(ValueDef { ty, origin: ValueOrigin::Inst(BlockId::new(bi as u32)) });
                        out.push(InstNode { result: Some(n), inst: Inst::Unary { op: UnOp::FNegate, a: v } });
                        Ok(n)
                    };
                    let x = if negate_x { negated(x, &mut out)? } else { x };
                    let addend = if negate_addend { negated(addend, &mut out)? } else { addend };
                    out.push(InstNode {
                        result: Some(result),
                        inst: Inst::Glsl {
                            op: GlslOp::Fma,
                            args: vec![x, y, addend].into_boxed_slice(),
                            contract: Contraction::Allowed,
                        },
                    });
                    fused += 1;
                }
                _ => out.push(node),
            }
        }
        m.blocks[bi].insts = out;
    }
    if fused > 0 {
        crate::spirv::dead::remove_dead_keeping(m, &[], meter)?;
    }
    Ok(fused)
}
