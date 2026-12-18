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
//! (`spirv::dead`). `half` alike (measured: a Mac fuses every single-use form in `half` too), as the
//! `float` fused multiply-add of the widened operands narrowed once to `half`.

use std::collections::HashMap;

use crate::budget::Meter;
use crate::error::{Error, InternalError, InternalKind};
use crate::spirv::ids::{BlockId, TypeId, Value};
use crate::spirv::ir::{
    BinOp, Contraction, ConvOp, Decl, GlslOp, Inst, InstNode, Type, TypedModule, UnOp, ValueDef, ValueOrigin,
};

fn invariant(detail: &str) -> Error {
    Error::Internal(InternalError::new(InternalKind::Invariant, detail))
}

/// The width of `v`'s float scalar or vector type in `m` (16 or 32), if it is one.
fn float_width(m: &TypedModule, v: Value) -> Option<u8> {
    let def = m.values.get(v.index())?;
    match m.types.get(def.ty) {
        Ok(Type::Float { width: w @ (16 | 32) }) => Some(*w),
        Ok(Type::Vector { elem, .. }) => match m.types.get(*elem) {
            Ok(Type::Float { width: w @ (16 | 32) }) => Some(*w),
            _ => None,
        },
        _ => None,
    }
}

fn is_f32(m: &TypedModule, v: Value) -> bool {
    float_width(m, v) == Some(32)
}

/// Intern type `t`, declaring it when new (as `half_hold` does).
fn ty(m: &mut TypedModule, t: Type) -> Result<TypeId, Error> {
    let (id, fresh) = m.types.intern(t, &m.consts)?;
    if fresh {
        m.decls.push(Decl::Type(id));
    }
    Ok(id)
}

/// The 32-bit float form of 16-bit float scalar or vector type `t`.
fn widened(m: &mut TypedModule, t: TypeId) -> Result<TypeId, Error> {
    let w = match m.types.get(t)?.clone() {
        Type::Vector { len, .. } => {
            let f = ty(m, Type::Float { width: 32 })?;
            Type::Vector { elem: f, len }
        }
        _ => Type::Float { width: 32 },
    };
    ty(m, w)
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
                    if reads.get(&result) == Some(&1) && float_width(m, result).is_some() =>
                {
                    muls.insert(result, (a, b));
                    out.push(node);
                }
                Inst::Binary { op: op @ (BinOp::FAdd | BinOp::FSub), a, b, contract: Contraction::Allowed }
                    if float_width(m, result).is_some() =>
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
                    if is_f32(m, result) {
                        out.push(InstNode {
                            result: Some(result),
                            inst: Inst::Glsl {
                                op: GlslOp::Fma,
                                args: vec![x, y, addend].into_boxed_slice(),
                                contract: Contraction::Allowed,
                            },
                        });
                    } else {
                        // `half`: the `float` fused multiply-add of the widened operands (their product exact in
                        // `float`), narrowed once to `half`; a device's 16-bit `Fma` may round its multiply apart
                        // (lavapipe's does)
                        let half_ty = m.values[result.index()].ty;
                        let wide_ty = widened(m, half_ty)?;
                        let mut fresh = |out: &mut Vec<InstNode>, ty: TypeId, inst: Inst| -> Result<Value, Error> {
                            let n = Value::new(u32::try_from(m.values.len()).map_err(|_| invariant("value ids"))?);
                            m.values.push(ValueDef { ty, origin: ValueOrigin::Inst(BlockId::new(bi as u32)) });
                            out.push(InstNode { result: Some(n), inst });
                            Ok(n)
                        };
                        let widen = |v: Value| Inst::Convert { op: ConvOp::FConvert, a: v, contract: Contraction::Allowed };
                        let wx = fresh(&mut out, wide_ty, widen(x))?;
                        let wy = fresh(&mut out, wide_ty, widen(y))?;
                        let wc = fresh(&mut out, wide_ty, widen(addend))?;
                        let f = fresh(&mut out, wide_ty, Inst::Glsl {
                            op: GlslOp::Fma,
                            args: vec![wx, wy, wc].into_boxed_slice(),
                            contract: Contraction::Allowed,
                        })?;
                        out.push(InstNode {
                            result: Some(result),
                            inst: Inst::Convert { op: ConvOp::FConvert, a: f, contract: Contraction::Allowed },
                        });
                    }
                    fused += 1;
                }
                Inst::Binary { op: BinOp::Dot, a, b, .. } if float_width(m, result).is_some() => {
                    dot_chain(m, bi, &mut out, result, a, b)?;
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

/// A new value of type `ty` defined by `inst`, appended to `out` (in block `bi`).
fn fresh(m: &mut TypedModule, bi: usize, out: &mut Vec<InstNode>, ty: TypeId, inst: Inst) -> Result<Value, Error> {
    let n = Value::new(u32::try_from(m.values.len()).map_err(|_| invariant("value ids"))?);
    m.values.push(ValueDef { ty, origin: ValueOrigin::Inst(BlockId::new(bi as u32)) });
    out.push(InstNode { result: Some(n), inst });
    Ok(n)
}

/// `OpDot` as a Mac's GPU computes `dot` (measured: tools/gpu-precision, float and half alike):
/// `fma(x3, y3, fma(x2, y2, fma(x1, y1, x0 * y0)))`, each step rounded once to the result's width (a `half` one
/// computed in `float` from the widened lanes and narrowed at each step). `result` is defined last.
fn dot_chain(m: &mut TypedModule, bi: usize, out: &mut Vec<InstNode>, result: Value, a: Value, b: Value) -> Result<(), Error> {
    let scalar = m.values[result.index()].ty;
    let lanes = match m.types.get(m.values[a.index()].ty)? {
        Type::Vector { len, .. } => *len as u32,
        _ => 1,
    };
    let half = float_width(m, result) == Some(16);
    let wide = if half { ty(m, Type::Float { width: 32 })? } else { scalar };
    let mut lane = |m: &mut TypedModule, out: &mut Vec<InstNode>, v: Value, i: u32| -> Result<Value, Error> {
        let e = fresh(m, bi, out, scalar, Inst::CompositeExtract { composite: v, indices: vec![i].into_boxed_slice() })?;
        if half {
            fresh(m, bi, out, wide, Inst::Convert { op: ConvOp::FConvert, a: e, contract: Contraction::Allowed })
        } else {
            Ok(e)
        }
    };
    let narrow = |m: &mut TypedModule, out: &mut Vec<InstNode>, v: Value, last: bool| -> Result<Value, Error> {
        let inst = Inst::Convert { op: ConvOp::FConvert, a: v, contract: Contraction::Allowed };
        if last {
            out.push(InstNode { result: Some(result), inst });
            Ok(result)
        } else {
            let h = fresh(m, bi, out, scalar, inst)?;
            fresh(m, bi, out, wide, Inst::Convert { op: ConvOp::FConvert, a: h, contract: Contraction::Allowed })
        }
    };
    let (x0, y0) = (lane(m, out, a, 0)?, lane(m, out, b, 0)?);
    let mul = Inst::Binary { op: BinOp::FMul, a: x0, b: y0, contract: Contraction::Forbidden };
    let mut acc = if lanes == 1 && !half {
        out.push(InstNode { result: Some(result), inst: mul });
        return Ok(());
    } else {
        let p = fresh(m, bi, out, wide, mul)?;
        if half { narrow(m, out, p, lanes == 1)? } else { p }
    };
    for i in 1..lanes {
        let (x, y) = (lane(m, out, a, i)?, lane(m, out, b, i)?);
        let inst = Inst::Glsl { op: GlslOp::Fma, args: vec![x, y, acc].into_boxed_slice(), contract: Contraction::Allowed };
        let last = i + 1 == lanes;
        if half {
            let f = fresh(m, bi, out, wide, inst)?;
            acc = narrow(m, out, f, last)?;
        } else if last {
            out.push(InstNode { result: Some(result), inst });
        } else {
            acc = fresh(m, bi, out, wide, inst)?;
        }
    }
    Ok(())
}
