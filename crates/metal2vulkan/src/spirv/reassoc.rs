//! Fast-math sums added in the order a Mac's GPU compiler adds them (juicebox: like-a-Mac).
//!
//! Measured black-box against a Mac VM (juicebox's `tools/gpu-precision/sumorder` and `FINDINGS.md`): Metal on a Mac
//! does not add a fast-math sum in the order its AIR writes it. It reassociates it, as LLVM's `Reassociate` pass does
//! with today's ranks, and then regroups consecutive subtractions as `InstCombine` does:
//!
//! 1. Every value is ranked. A value that reads or writes memory or has another effect (a load, a texture sample, a
//!    call, an atomic, a barrier, a derivative or group operation) or is a phi is ranked by its position: each block
//!    starts a new band (`band << 16`) and these values count up within it. Every other value is ranked one above
//!    the highest-ranked value it reads (Metal's pure intrinsics included, which LLVM's older ranks, and the Metal
//!    toolchain's own `air-opt`, pin by position instead); a negation is not counted; a constant is 0.
//! 2. A sum is the tree of single-use, fast-math (`Contraction::Allowed`) float additions, subtractions and
//!    negations under an addition or subtraction that is not itself such an operand. Its terms, with their signs, are
//!    taken in LLVM's `LinearizeExprTree` order, sorted by rank (a stable sort, highest first) and added as a chain,
//!    the two lowest-ranked first.
//! 3. `(X - Y) - Z` becomes `X - (Y + Z)`: in the chain, a subtracted term after a subtraction joins the term
//!    subtracted before it.
//!
//! Terms selected (`OpSelect`) on conditions that are the same for every invocation (no stage input in their
//! making) work otherwise on a Mac: on two or more different such conditions, a sum is added as written (measured);
//! such sums are left as they are. On one such condition, and on conditions that vary by invocation, the rule above
//! holds (measured exact on every probe of those kinds).
//!
//! Ranks are taken on the SPIR-V, which is not the AIR the Mac ranked: bounds checks split blocks and built-ins are
//! emulated in many instructions. So the whole function is one band; the AIR's arguments keep the ranks the AIR gave
//! them (seeded by the lowering, `air`), as do stage-input loads; and a load from a function-local variable takes the
//! rank of the value last stored there.
//!
//! A sum already shaped as a chain is left as it is (see `is_chain`): a library Metal's front end optimized has its
//! sums in the back end's order already, and re-deriving that order from SPIR-V ranks is less exact than keeping it
//! (measured on Visor's icon: reordering every sum, 63,393 pixels from the Mac; only the others, 10,591, against
//! 10,602 without the pass; RenderBox's distance filter with the Mac's inputs, exact). Unoptimized AIR whose chains
//! are in another order (a probe built at -O0) is then not matched.
//!
//! `$METAL2VULKAN_REASSOC_SCOPE` (measuring only) picks other sums to reorder: `none`, `all`, `half-only`,
//! `float-only`, `varying-only`; `$METAL2VULKAN_REASSOC_TRACE` prints the sums, terms and ranks on standard error.

use std::collections::{HashMap, HashSet};

use crate::budget::Meter;
use crate::error::{Error, InternalError, InternalKind};
use crate::spirv::ids::{BlockId, TypeId, Value};
use crate::spirv::ir::{BinOp, Contraction, Inst, InstNode, StorageClass, Type, TypedModule, UnOp, ValueDef, ValueOrigin};

fn invariant(detail: &str) -> Error {
    Error::Internal(InternalError::new(InternalKind::Invariant, detail))
}

/// Whether `v` is a 16- or 32-bit float scalar or vector.
fn is_float(m: &TypedModule, v: Value) -> bool {
    let Some(def) = m.values.get(v.index()) else { return false };
    match m.types.get(def.ty) {
        Ok(Type::Float { width: 16 | 32 }) => true,
        Ok(Type::Vector { elem, .. }) => matches!(m.types.get(*elem), Ok(Type::Float { width: 16 | 32 })),
        _ => false,
    }
}

/// Whether `inst` is ranked by its position: it reads or writes memory, or has another effect a reorder must keep
/// (LLVM's `mayHaveNonDefUseDependency`).
fn pinned(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::Load { .. }
            | Inst::Store { .. }
            | Inst::Call { .. }
            | Inst::AtomicLoad { .. }
            | Inst::AtomicStore { .. }
            | Inst::Atomic { .. }
            | Inst::AtomicCompareExchange { .. }
            | Inst::ImageTexelPointer { .. }
            | Inst::ControlBarrier { .. }
            | Inst::MemoryBarrier { .. }
            | Inst::ImageSample { .. }
            | Inst::ImageFetch { .. }
            | Inst::ImageGather { .. }
            | Inst::ImageDrefGather { .. }
            | Inst::ImageRead { .. }
            | Inst::ColorAttachmentRead { .. }
            | Inst::ImageWrite { .. }
            | Inst::ImageQuery { .. }
            | Inst::ImageQueryLod { .. }
            | Inst::ArrayLength { .. }
            | Inst::Derivative { .. }
            | Inst::Group { .. }
            | Inst::BeginInterlock { .. }
            | Inst::EndInterlock { .. }
            | Inst::DemoteToHelperInvocation { .. }
            | Inst::IsHelperInvocation { .. }
            | Inst::SetMeshOutputs { .. }
            | Inst::RayQuery { .. }
    )
}

/// A term of a sum: the value and whether it is subtracted.
#[derive(Clone, Copy, Debug)]
struct Term {
    value: Value,
    negative: bool,
}

/// How a chain's terms are combined: a term, a sum, a difference, or a negation.
enum Node {
    Term(Value),
    Add(Box<Node>, Box<Node>),
    Sub(Box<Node>, Box<Node>),
    Neg(Box<Node>),
}

/// Reorders `m`'s fast-math sums (the module docs); answers how many.
///
/// `air`: the values the lowering made for the AIR's arguments, with LLVM's ranks of those arguments ([`air_ranks`]).
pub fn reassociate(m: &mut TypedModule, air: &HashMap<Value, u64>, meter: &mut Meter) -> Result<usize, Error> {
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
    // each value's defining instruction: (block, index)
    let mut def: HashMap<Value, (usize, usize)> = HashMap::new();
    for (bi, b) in m.blocks.iter().enumerate() {
        for (ni, n) in b.insts.iter().enumerate() {
            if let Some(r) = n.result {
                def.insert(r, (bi, ni));
            }
        }
    }
    let ranks = rank_all(m, air);
    let varying = varying_values(m);
    // ($METAL2VULKAN_REASSOC_SCOPE: which sums are reordered: "all" but those on two or more uniform conditions; by
    // default those with no term selected on a uniform condition; "varying-only", those whose every term varies)
    let scope = std::env::var("METAL2VULKAN_REASSOC_SCOPE").unwrap_or_default();
    // ($METAL2VULKAN_REASSOC_TRACE: what the pass sees, on standard error)
    let trace = std::env::var_os("METAL2VULKAN_REASSOC_TRACE").is_some();
    if trace {
        let mut adds: HashMap<String, usize> = HashMap::new();
        for b in &m.blocks {
            for n in &b.insts {
                if let (Some(r), Inst::Binary { op: op @ (BinOp::FAdd | BinOp::FSub), contract, .. }) = (n.result, &n.inst) {
                    let w = m.values.get(r.index()).and_then(|d| m.types.get(d.ty).ok()).map(|t| format!("{t:?}")).unwrap_or_default();
                    *adds.entry(format!("{op:?} {contract:?} {}", w.chars().take(40).collect::<String>())).or_default() += 1;
                }
            }
        }
        eprintln!("reassoc: {} blocks; adds {:?}; {} values ranked from the AIR", m.blocks.len(), adds, air.len());
    }

    let mut changed = 0usize;
    for bi in 0..m.blocks.len() {
        // the sums' roots in this block
        let interior = |m: &TypedModule, v: Value| -> bool {
            let Some(&(b, i)) = def.get(&v) else { return false };
            b == bi && reads.get(&v) == Some(&1) && is_reassociable(&m.blocks[b].insts[i].inst) && is_float(m, v)
        };
        let mut roots: Vec<(usize, Vec<Term>)> = Vec::new();
        {
            let block = &m.blocks[bi];
            // the values read by a reassociable operation of this block
            let mut read_by_sum: HashSet<Value> = HashSet::new();
            for n in &block.insts {
                if is_reassociable(&n.inst) {
                    n.inst.for_each_value(|v| {
                        read_by_sum.insert(v);
                    });
                }
            }
            for (ni, n) in block.insts.iter().enumerate() {
                let Some(r) = n.result else { continue };
                if !matches!(n.inst, Inst::Binary { op: BinOp::FAdd | BinOp::FSub, contract: Contraction::Allowed, .. }) || !is_float(m, r) {
                    continue;
                }
                if read_by_sum.contains(&r) && interior(m, r) {
                    continue; // an operand of a larger sum
                }
                let terms = linearize(m, r, &def, &|v| interior(m, v));
                let half = m.values.get(r.index()).and_then(|d| m.types.get(d.ty).ok()).is_some_and(|t| match t {
                    Type::Float { width } => *width == 16,
                    Type::Vector { elem, .. } => matches!(m.types.get(*elem), Ok(Type::Float { width: 16 })),
                    _ => false,
                });
                let chain_shaped = is_chain(m, r, &def, &|v| interior(m, v));
                let uniform = match scope.as_str() {
                    "none" => true,
                    "non-chains" | "" => chain_shaped || any_uniform_select(m, &terms, &def, &varying),
                    "half-only" => !half || any_uniform_select(m, &terms, &def, &varying),
                    "float-only" => half || any_uniform_select(m, &terms, &def, &varying),
                    "all" => uniformly_selected(m, &terms, &def, &varying),
                    "varying-only" => terms.iter().any(|t| !varying.contains(&t.value)) || any_uniform_select(m, &terms, &def, &varying),
                    _ => any_uniform_select(m, &terms, &def, &varying),
                };
                if trace {
                    let shown: Vec<String> = terms
                        .iter()
                        .map(|t| format!("{}{}@{:x}{}", if t.negative { "-" } else { "+" }, t.value.index(), ranks.get(&t.value).copied().unwrap_or(0), if air.contains_key(&t.value) { "*" } else { "" }))
                        .collect();
                    eprintln!("reassoc: block {bi} sum {} of {} terms{}: {}", r.index(), terms.len(), if uniform { " (uniformly selected: kept)" } else { "" }, shown.join(" "));
                    if terms.len() >= 3 {
                        for t in &terms {
                            let Some(&(tb, ti)) = def.get(&t.value) else { continue };
                            let inst = &m.blocks[tb].insts[ti].inst;
                            let mut ops = Vec::new();
                            inst.for_each_value(|v| ops.push(format!("{}@{:x}{}", v.index(), ranks.get(&v).copied().unwrap_or(0), if air.contains_key(&v) { "*" } else { "" })));
                            let kind = format!("{inst:?}");
                            eprintln!("reassoc:   term {} (block {tb}): {} reads {}", t.value.index(), kind.chars().take(60).collect::<String>(), ops.join(" "));
                            // the first term's condition: the path of its highest-ranked operands down to a ranked root
                            if std::ptr::eq(t, &terms[0]) {
                                let mut v = match inst { Inst::Select { cond, .. } => *cond, _ => t.value };
                                for _ in 0..40 {
                                    let Some(&(vb, vi)) = def.get(&v) else { eprintln!("reassoc:     {} (no instruction) @{}", v.index(), ranks.get(&v).copied().unwrap_or(0) & 0xffff); break };
                                    let vin = &m.blocks[vb].insts[vi].inst;
                                    eprintln!("reassoc:     {} @{} (block {vb}): {}", v.index(), ranks.get(&v).copied().unwrap_or(0) & 0xffff, format!("{vin:?}").chars().take(110).collect::<String>());
                                    let mut best: Option<(u64, Value)> = None;
                                    vin.for_each_value(|o| {
                                        let r = ranks.get(&o).copied().unwrap_or(0);
                                        if best.map_or(true, |(br, _)| r > br) { best = Some((r, o)); }
                                    });
                                    match best { Some((_, o)) if ranks.get(&o).copied().unwrap_or(0) > 0 => v = o, _ => break }
                                }
                            }
                        }
                    }
                }
                if terms.len() >= 3 && !uniform {
                    roots.push((ni, terms));
                }
            }
        }
        if roots.is_empty() {
            continue;
        }
        let roots: HashMap<usize, Vec<Term>> = roots.into_iter().collect();
        let insts = std::mem::take(&mut m.blocks[bi].insts);
        let mut out = Vec::with_capacity(insts.len() + roots.len() * 4);
        for (ni, node) in insts.into_iter().enumerate() {
            let (Some(result), Some(terms)) = (node.result, roots.get(&ni)) else {
                out.push(node);
                continue;
            };
            let chain = chain(terms, &ranks);
            let ty = m.values[result.index()].ty;
            emit(m, bi, &mut out, ty, &chain, Some(result))?;
            changed += 1;
        }
        m.blocks[bi].insts = out;
    }
    if changed > 0 {
        crate::spirv::dead::remove_dead_keeping(m, &[], meter)?;
    }
    Ok(changed)
}

/// Whether `inst` is an operation a sum is made of: a fast-math float addition, subtraction or negation.
fn is_reassociable(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::Binary { op: BinOp::FAdd | BinOp::FSub, contract: Contraction::Allowed, .. } | Inst::Unary { op: UnOp::FNegate, .. }
    )
}

/// The terms of the sum at `root`, with their signs, in LLVM's `LinearizeExprTree` order: a worklist from the root,
/// the last pushed taken first, each operation's operands in order; an operand that is itself part of the sum
/// (`interior`) is pushed, any other is a term.
fn linearize(m: &TypedModule, root: Value, def: &HashMap<Value, (usize, usize)>, interior: &dyn Fn(Value) -> bool) -> Vec<Term> {
    let mut terms = Vec::new();
    let mut work = vec![(root, false)];
    while let Some((v, negative)) = work.pop() {
        let Some(&(b, i)) = def.get(&v) else { continue };
        let operands: Vec<(Value, bool)> = match &m.blocks[b].insts[i].inst {
            Inst::Binary { op: BinOp::FAdd, a, b, .. } => vec![(*a, negative), (*b, negative)],
            Inst::Binary { op: BinOp::FSub, a, b, .. } => vec![(*a, negative), (*b, !negative)],
            Inst::Unary { op: UnOp::FNegate, a } => vec![(*a, !negative)],
            _ => vec![],
        };
        for (o, s) in operands {
            if interior(o) {
                work.push((o, s));
            } else {
                terms.push(Term { value: o, negative: s });
            }
        }
    }
    terms
}

/// Every value's rank (the module docs, step 1), as the function's AIR would rank it: the AIR's arguments (stage
/// inputs and builtins, loaded here from `Input` variables) ranked low and apart, 3 up, as LLVM ranks arguments; and
/// one band for the whole function, the pinned values counted up through its blocks in layout order. The lowering
/// splits a block of the AIR into several (a bounds-checked buffer access is a branch and a phi), so a band per block
/// here would rank by blocks the AIR doesn't have.
fn rank_all(m: &TypedModule, arguments_of_air: &HashMap<Value, u64>) -> HashMap<Value, u64> {
    // the values the lowering made for the AIR's arguments (a builtin it computes, a stage input it loads), ranked as
    // LLVM ranks those arguments
    let mut ranks: HashMap<Value, u64> = arguments_of_air.clone();
    let is_input_ptr = |p: Value| -> bool {
        m.values
            .get(p.index())
            .and_then(|d| m.types.get(d.ty).ok())
            .is_some_and(|t| matches!(t, Type::Pointer { class: StorageClass::Input, .. }))
    };
    // a `Function` or `Private` variable is the lowering's (a demoted phi, a held value): the AIR has none, so a load
    // from one is ranked as what was last stored there, not as a memory read
    let is_local_ptr = |p: Value| -> bool {
        m.values
            .get(p.index())
            .and_then(|d| m.types.get(d.ty).ok())
            .is_some_and(|t| matches!(t, Type::Pointer { class: StorageClass::Function | StorageClass::Private, .. }))
    };
    let base: u64 = 3 << 16;
    let mut arguments: u64 = 2;
    let mut pos = base;
    // the local loads, each with the value last stored to its pointer before it (in layout order)
    let mut stored: HashMap<Value, Value> = HashMap::new();
    let mut local_loads: Vec<(Value, Option<Value>)> = Vec::new();
    for b in &m.blocks {
        for phi in &b.phis {
            pos += 1;
            ranks.insert(phi.result, pos);
        }
        for n in &b.insts {
            if let Inst::Store { ptr, value, .. } = &n.inst {
                if is_local_ptr(*ptr) {
                    stored.insert(*ptr, *value);
                    continue;
                }
            }
            let Some(r) = n.result else { continue };
            if ranks.contains_key(&r) {
                continue;
            }
            match &n.inst {
                Inst::Load { ptr, .. } if is_input_ptr(*ptr) => {
                    arguments += 1;
                    ranks.insert(r, arguments);
                }
                Inst::Load { ptr, .. } if is_local_ptr(*ptr) => local_loads.push((r, stored.get(ptr).copied())),
                inst if pinned(inst) => {
                    pos += 1;
                    ranks.insert(r, pos);
                }
                _ => {}
            }
        }
    }
    // the rest: one above what they read (a negation not counted), in definition order; a local load as its value
    let local: HashMap<Value, Option<Value>> = local_loads.into_iter().collect();
    for b in &m.blocks {
        for n in &b.insts {
            let Some(r) = n.result else { continue };
            if ranks.contains_key(&r) {
                continue;
            }
            if let Some(from) = local.get(&r) {
                let rank = from.map_or(0, |v| value_rank(m, &ranks, v));
                ranks.insert(r, rank);
                continue;
            }
            let mut rank = 0u64;
            n.inst.for_each_value(|v| {
                if rank != base {
                    rank = rank.max(value_rank(m, &ranks, v));
                }
            });
            let negation = matches!(n.inst, Inst::Unary { op: UnOp::FNegate | UnOp::SNegate | UnOp::Not, .. });
            ranks.insert(r, if negation { rank } else { rank + 1 });
        }
    }
    ranks
}

/// `v`'s rank: computed already, or 0 (a constant, a global's pointer, an undefined value).
fn value_rank(m: &TypedModule, ranks: &HashMap<Value, u64>, v: Value) -> u64 {
    if let Some(&r) = ranks.get(&v) {
        return r;
    }
    match m.values.get(v.index()).map(|d| d.origin) {
        Some(ValueOrigin::Param { index, .. }) => 3 + u64::from(index),
        _ => 0,
    }
}

/// The values that vary by invocation: what a stage input (a builtin or varying) is loaded into, and everything made
/// from one (phis by their incoming values, to a fixed point).
fn varying_values(m: &TypedModule) -> HashSet<Value> {
    let mut varying: HashSet<Value> = HashSet::new();
    let is_input_ptr = |m: &TypedModule, p: Value| -> bool {
        m.values
            .get(p.index())
            .and_then(|d| m.types.get(d.ty).ok())
            .is_some_and(|t| matches!(t, Type::Pointer { class: StorageClass::Input, .. }))
    };
    loop {
        let before = varying.len();
        for b in &m.blocks {
            for phi in &b.phis {
                if phi.incoming.iter().any(|(v, _)| varying.contains(v)) {
                    varying.insert(phi.result);
                }
            }
            for n in &b.insts {
                let Some(r) = n.result else { continue };
                if varying.contains(&r) {
                    continue;
                }
                let from_input = matches!(&n.inst, Inst::Load { ptr, .. } if is_input_ptr(m, *ptr));
                let mut any = false;
                n.inst.for_each_value(|v| any |= varying.contains(&v));
                if from_input || any {
                    varying.insert(r);
                }
            }
        }
        if varying.len() == before {
            return varying;
        }
    }
}

/// Whether the sum's terms are selected on two or more different conditions that are the same for every invocation
/// (a sum a Mac adds as written; the module docs).
fn uniformly_selected(m: &TypedModule, terms: &[Term], def: &HashMap<Value, (usize, usize)>, varying: &HashSet<Value>) -> bool {
    let mut conditions: HashSet<Value> = HashSet::new();
    for t in terms {
        let Some(&(b, i)) = def.get(&t.value) else { continue };
        if let Inst::Select { cond, .. } = &m.blocks[b].insts[i].inst {
            if !varying.contains(cond) {
                conditions.insert(*cond);
            }
        }
    }
    conditions.len() >= 2
}

/// Whether the sum at `v` already has the shape a Mac's compiler leaves a sum in: a chain, each step adding or
/// subtracting one term to what came before (`interior` names the sum's own operations), a subtracted run grouped
/// as `X - (Y + Z + ...)` (InstCombine's), or a negated such chain. In an optimized library such a sum came out of
/// Metal's front end, which reassociates as the back end does, and the back end then keeps it (measured: AIR the
/// toolchain has optimized is added as written); only a sum of another shape is reordered.
fn is_chain(m: &TypedModule, v: Value, def: &HashMap<Value, (usize, usize)>, interior: &dyn Fn(Value) -> bool) -> bool {
    // a left-leaning chain of additions of terms (a subtracted run's sum)
    fn adds_only(m: &TypedModule, v: Value, def: &HashMap<Value, (usize, usize)>, interior: &dyn Fn(Value) -> bool) -> bool {
        if !interior(v) {
            return true;
        }
        let Some(&(b, i)) = def.get(&v) else { return true };
        match &m.blocks[b].insts[i].inst {
            Inst::Binary { op: BinOp::FAdd, a, b: y, .. } => !interior(*y) && adds_only(m, *a, def, interior),
            _ => false,
        }
    }
    if !interior(v) {
        return true;
    }
    let Some(&(b, i)) = def.get(&v) else { return true };
    match &m.blocks[b].insts[i].inst {
        Inst::Unary { op: UnOp::FNegate, a } => is_chain(m, *a, def, interior),
        Inst::Binary { op: BinOp::FAdd, a, b: y, .. } => {
            (!interior(*y) && is_chain(m, *a, def, interior)) || (!interior(*a) && is_chain(m, *y, def, interior))
        }
        Inst::Binary { op: BinOp::FSub, a, b: y, .. } => adds_only(m, *y, def, interior) && is_chain(m, *a, def, interior),
        _ => true,
    }
}

/// Whether any of the sum's terms is selected on a condition that is the same for every invocation.
fn any_uniform_select(m: &TypedModule, terms: &[Term], def: &HashMap<Value, (usize, usize)>, varying: &HashSet<Value>) -> bool {
    terms.iter().any(|t| {
        def.get(&t.value).is_some_and(|&(b, i)| matches!(&m.blocks[b].insts[i].inst, Inst::Select { cond, .. } if !varying.contains(cond)))
    })
}

/// The sum's terms as a Mac adds them (the module docs, steps 2 and 3).
fn chain(terms: &[Term], ranks: &HashMap<Value, u64>) -> Node {
    let rank = |t: &Term| ranks.get(&t.value).copied().unwrap_or(0);
    // highest rank first, ties in the linearized order (a stable sort), then read lowest first
    let mut order: Vec<usize> = (0..terms.len()).collect();
    order.sort_by(|&x, &y| rank(&terms[y]).cmp(&rank(&terms[x])));
    order.reverse();
    let (mut a, mut b) = (terms[order[0]], terms[order[1]]);
    if a.negative && !b.negative {
        std::mem::swap(&mut a, &mut b);
    }
    let mut node = match (a.negative, b.negative) {
        (false, false) => Node::Add(Box::new(Node::Term(a.value)), Box::new(Node::Term(b.value))),
        (false, true) => Node::Sub(Box::new(Node::Term(a.value)), Box::new(Node::Term(b.value))),
        _ => Node::Neg(Box::new(Node::Add(Box::new(Node::Term(a.value)), Box::new(Node::Term(b.value))))),
    };
    for &k in &order[2..] {
        let t = terms[k];
        node = if !t.negative {
            Node::Add(Box::new(node), Box::new(Node::Term(t.value)))
        } else {
            match node {
                // (X - Y) - Z -> X - (Y + Z)
                Node::Sub(x, y) => Node::Sub(x, Box::new(Node::Add(y, Box::new(Node::Term(t.value))))),
                other => Node::Sub(Box::new(other), Box::new(Node::Term(t.value))),
            }
        };
    }
    node
}

/// Appends the instructions computing `node` (of type `ty`) to `out`; the last one defines `result` when given.
fn emit(m: &mut TypedModule, bi: usize, out: &mut Vec<InstNode>, ty: TypeId, node: &Node, result: Option<Value>) -> Result<Value, Error> {
    let inst = match node {
        Node::Term(v) => return Ok(*v),
        Node::Add(x, y) | Node::Sub(x, y) => {
            let a = emit(m, bi, out, ty, x, None)?;
            let b = emit(m, bi, out, ty, y, None)?;
            let op = if matches!(node, Node::Add(..)) { BinOp::FAdd } else { BinOp::FSub };
            Inst::Binary { op, a, b, contract: Contraction::Allowed }
        }
        Node::Neg(x) => {
            let a = emit(m, bi, out, ty, x, None)?;
            Inst::Unary { op: UnOp::FNegate, a }
        }
    };
    let v = match result {
        Some(r) => r,
        None => {
            let n = Value::new(u32::try_from(m.values.len()).map_err(|_| invariant("value ids"))?);
            m.values.push(ValueDef { ty, origin: ValueOrigin::Inst(BlockId::new(bi as u32)) });
            n
        }
    };
    out.push(InstNode { result: Some(v), inst });
    Ok(v)
}


/// LLVM's ranks of the AIR's values, indexed by [`crate::air::ir::ValueId`], as a Mac's compiler ranks them (the module
/// docs, step 1): arguments 3 up; each block a band; phis, memory accesses and calls that read or write memory or
/// must not move (textures, atomics, barriers, group and derivative operations, calls of functions) ranked by
/// position in it; every other value one above what it reads, a negation not counted; constants 0.
pub fn air_ranks(body: &crate::air::ir::Body, values: &crate::air::ir::ValueIndex) -> Vec<u64> {
    use crate::air::intrinsics::AirIntrinsic as A;
    use crate::air::ir::{Callee, InstKind as K, Value as AV};
    let mut ranks = vec![0u64; values.len()];
    let mut rank: u64 = 2;
    for id in 0..values.len() {
        if let Some(AV::Arg(_)) = values.value(crate::air::ir::ValueId::new(id as u32)) {
            rank += 1;
            ranks[id] = rank;
        }
    }
    let pinned = |k: &K| -> bool {
        match k {
            K::Phi { .. } | K::Alloca { .. } | K::Load { .. } | K::Store { .. } | K::AtomicRmw { .. } | K::CmpXchg { .. } | K::Fence(_) => true,
            K::Call(c) => match &c.callee {
                Callee::Air { op, .. } => !matches!(
                    op,
                    A::Math(..) | A::Convert(..) | A::Pack(..) | A::BoolReduce(..) | A::FunctionConstant(..) | A::SimdgroupSize(..) | A::GlobalBuiltin(..) | A::WorkItem(..)
                ),
                _ => true,
            },
            _ => false,
        }
    };
    let id_of = |v: AV| values.id(v).map(|i| i.index());
    let mut bases = Vec::new();
    for b in body.blocks.values() {
        rank += 1;
        let base = rank << 16;
        bases.push(base);
        let mut pos = base;
        for i in b.inst_ids() {
            if let (Some(inst), Some(id)) = (body.insts.get(i), id_of(AV::Inst(i))) {
                if pinned(&inst.kind) {
                    pos += 1;
                    ranks[id] = pos;
                }
            }
        }
    }
    for (bi, b) in body.blocks.values().enumerate() {
        let cap = bases[bi];
        for i in b.inst_ids() {
            let (Some(inst), Some(id)) = (body.insts.get(i), id_of(AV::Inst(i))) else { continue };
            if ranks[id] != 0 || pinned(&inst.kind) {
                continue;
            }
            let mut r = 0u64;
            inst.kind.for_each_value(|v| {
                if r != cap {
                    if let Some(o) = id_of(v) {
                        r = r.max(ranks[o]);
                    }
                }
            });
            let negation = matches!(inst.kind, K::FNeg { .. });
            ranks[id] = if negation { r } else { r + 1 };
        }
    }
    ranks
}

