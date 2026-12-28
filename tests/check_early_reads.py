#!/usr/bin/env python3
"""cuobjdump -sass <binary> | python3 tests/check_early_reads.py [--all]

Fails if a kernel that is launched before its predecessor has finished reads a buffer of that predecessor
in front of its own wait. The compiler may move a __ldg over the wait, and also a plain read through a
`const T* __restrict__` parameter. CUDA 13.0 and 13.5 have done that. Use prim::ld_awaited for such a read.

It knows only the kernels and buffers listed in AWAITED. A pass says nothing about other kernels, about other
buffers, about waits on a flag inside a kernel, or about a pointer that a kernel keeps in shared memory first
(kv_win_cur in the split attention). A new overlapped kernel has to be added here by hand.
The buffers are named like the kernel's parameters; their offsets are computed from the headers.
--all is for the whole library: every listed kernel has to be in it and has to read every listed buffer.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIRST_ARG = 0x380
SIZES = {"int": 4, "int32_t": 4, "uint32_t": 4, "unsigned": 4, "float": 4, "uint64_t": 8, "size_t": 8, "bool": 1}
# Structs passed by value, aligned to 8: size and the pointer fields that AWAITED names as Struct.field.
STRUCTS = {"Rows": (40, {"Rows.x_norms": 0}), "PackedBf16DeviceView": (56, {})}

ACT = ("A_fp8", "A_scale")
EXPERT = ("x_fp8", "x_scale")
ROUTE = ("expert_rows", "pair_rw", "expert_offs", "active_exp", "d_num_active")  # written by the router kernel
W2 = ("act_fp8", "act_scale")
AWAITED = {
    "rt_linear_mxfp8_tc_decode_p12_kernel": ACT,
    "rt_fused_qkv_shard_mxfp8_p12_kernel": ACT,
    "rt_fused_qkv_post_norms_pdl_p15i_kernel": ("ag_buf",),
    "z2b_mxfp8_decode_tide_sma_kernel": ACT,
    "z2b_mxfp8_decode_wide_allwarp_kernel": ACT,
    "z2b_mxfp8_decode_woa_atomic_quant_kernel": ACT,
    "z2b_mxfp8_decode_coop4_kernel": ACT,
    "z2b_mxfp8_decode_seq16_kernel": ACT,
    "z2b_rides_idx_wqb_plus_iw_kernel": ("qr_fp8", "qr_sc"),
    "rt_shared_w1w3_swiglu_quant_144cta_p12_kernel": ACT,
    "rt_rides_shared_w1w3_plus_router_kernel": ACT + ("X_bf16",),
    "rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel": ACT + ("X_bf16",),
    "p20d_binv_cosched_shared_w1w3_plus_cert_int8_router_kernel": ACT + ("X_bf16",),
    "rt_router_gemv_p12_kernel": ("X",),
    "rt_router_rides_96cta_fused_kernel": ("X",),
    "rt_router_topk6_csr_pdl_p15i_kernel": ("raw_scores",),
    "rt_router_merge_top6_csr_pdl_p15i_kernel": ("ag_top6",),
    "p20d_cert_router_screen_gemv_96cta_kernel": ("X_bf16",),
    "p20d_cert_router_screen_standalone_kernel": ("X_bf16",),
    "p20d_cert_router_rescore_topk6_csr_kernel": ("d_surv_mask", "d_cand_eids", "d_cand_cnt"),
    "rt_moe_decode_w1w3_p13c_k32pp_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w1w3_p15i_k16seq_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w1w3_lpt_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w1w3_lpt_redasync_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w2_fast_p13c_kernel": W2,
    "rt_moe_decode_w2_wormhole_p15o_kernel": W2,
    "lctx_csa2_flash_decode_cqsp_splitk_kernel": ("Q_local",),
    "lctx_csa2_flash_split_merge_pdl_kernel": ("split_o", "split_ml", "kv_win_cur_commit"),
    "lctx_resolve_topk_phys_rows_pdl_kernel": ("comp_topk", "comp_topk_n"),
    "rt_mhc_post_update_phase1_96t_p15i_kernel": ("sub_out_ptr",),
    "rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel": ("x_raw_tmp", "sq_h4_8", "sq_x_8"),
    "rt_mhc_post_update_rsqrt_premix_256t_p12_kernel": ("sub_out_ptr",),
    "rt_mhc_pre_mix_rmsnorm_kernel": ("h4",),
    "router_shared_ldg256": ("a", "sa", "x"),
    "rt_moe_decode_lpt_fused_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w2_lpt_lockfree_kernel": W2,
    "rt_idx_weights_proj_cpasync_p12_kernel": ("X",),
    "score_kernel": ("iw",),
    "select_kernel": ("scores",),
    "ds41_ring_reduce4_f32_fused_mhc_epilogue_kernel": ("self_f32",),
    "ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel": ("self_f32",),
    "ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel": ("self_f32",),
    "dspark_router_warp_pdl_kernel": ("x",),
    "dspark_router_topk3_csr_pdl_kernel": ("raw_scores",),
    "dspark_moe_w1w3_fused_pdl_kernel": EXPERT,
    "rt_cert_int8_xnorm_init_kernel": ("X",),
    "g16_seed_kernel": ("X", "cand"),
    "g16_seed_packed12_kernel": ("X", "cand"),
    "g16_stage1_kernel": ("X", "Rows.x_norms"),
    "g16_stage2_kernel": ("X", "Rows.x_norms", "y1", "best_lb", "ids1", "masks1", "n_surv"),
    "g16_exact_kernel": ("X", "ids", "masks", "n_surv"),
    "g16_exact_packed12_kernel": ("X", "ids", "masks", "n_surv"),
    "g16_filter_wide_kernel": ("ub1", "best_lb"),
    "g16_merge_kernel": ("gathered",),
    "g16_final_kernel": ("scores", "ids", "n_surv", "Rows.x_norms"),
    "g16d_select_kernel": ("Y",),
    "g16d_refine_tc_kernel": ("X",),
    "g16d_refine_gemv_kernel": ("X",),
    "p17c_cert_int8_m16_fused_pass1_kernel": ("X",),
    "p17c_cert_int8_bounds_from_yhat_kernel": ("yhat_all",),
    "p17c_cert_filter_f32_m16_kernel": ("coarse_ub_f32", "best_lb"),
    "rt_cert_int8_rescore_part_kernel": ("X", "surv_ids", "surv_masks", "n_surv"),
    "rt_cert_int8_rescore_final_kernel": ("part_score", "part_id"),
    "rt_lm_head_pack_arg_cands_kernel": ("scores", "ids"),
}
# These wait at the first use, behind an "already waited" flag. The way around the wait is not followed.
WAIT_ONCE = {
    "z2b_mxfp8_decode_coop4_kernel", "z2b_mxfp8_decode_seq16_kernel",
    "rt_moe_decode_w2_fast_p13c_kernel", "rt_moe_decode_w2_wormhole_p15o_kernel",
}

FUNCTION = re.compile(r"Function :\s*(\S+)")
LINE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")
PREDICATE = re.compile(r"^@!?U?P\w+\s+")
REGISTER = re.compile(r"(?<!\w)(UR|R)(\d+)")
ARGUMENT = re.compile(r"c\[0x0\]\[(0x[0-9a-f]+)\]")
LOAD = re.compile(r"(LDG|LD|LDGSTS)(\.|$)")
NO_RESULT = ("ST", "BRA", "BRX", "JMP", "EXIT", "BAR", "MEMBAR", "LDGSTS", "CALL", "RET", "NOP", "BSSY", "BSYNC",
             "BREAK", "WARPSYNC", "ACQBULK", "PREEXIT", "KILL", "BPT", "YIELD", "CCTL", "PLOP", "UPLOP")


def offsets(kernel, names, sources):
    """Byte offsets of the named pointer parameters, from the kernel's definition."""
    for text in sources:
        at = re.search(r"\bvoid\s+(?:__launch_bounds__\([^)]*\)\s*)?" + kernel + r"\s*\(", text)
        if not at:
            continue
        found, off = {}, FIRST_ARG
        for arg in re.sub(r"//[^\n]*", "", text[at.end():at.end() + 6000]).split(","):
            arg = arg.replace("__restrict__", "").replace("const ", "").split("=")[0].strip()
            if "*" in arg:
                off = (off + 7) & ~7
                name = re.match(r"\w+", arg.split("*")[-1].strip())
                if name and name[0] in names:
                    found[off] = name[0]
                off += 8
            elif arg and arg.split()[0].split("::")[-1] in STRUCTS:
                off = (off + 7) & ~7
                size, fields = STRUCTS[arg.split()[0].split("::")[-1]]
                found.update({off + at: field for field, at in fields.items() if field in names})
                off += size
            else:
                size = SIZES.get(arg.split()[0] if arg else "")
                if not size:
                    break
                off = ((off + size - 1) & ~(size - 1)) + size
            if len(found) == len(names):
                return found
        sys.exit(f"FAIL {kernel}: cannot find the parameters {names}, correct AWAITED")
    sys.exit(f"FAIL {kernel}: no definition in the headers, correct AWAITED")


def kernel_name(symbol):
    # A mangled name is its length and the name. In "N_129rt_..." the length is 29, the 1 belongs to the namespace.
    for m in re.finditer(r"\d+", symbol):
        for first in range(m.start(), m.end()):
            name = symbol[m.end():m.end() + int(symbol[first:m.end()])]
            if name in AWAITED:
                return name
    return None


def functions(lines):
    name, code = None, []
    for line in lines:
        head = FUNCTION.search(line)
        if head:
            if name:
                yield name, code
            name, code = head[1] if kernel_name(head[1]) else None, []
        elif name:
            m = LINE.search(line)
            if m:
                code.append((int(m[1], 16), m[2]))
    if name:
        yield name, code


def split(text):
    parts = PREDICATE.sub("", text).split(None, 1)
    return parts[0], ([x.strip() for x in re.split(r",(?![^\[]*\])", parts[1])] if len(parts) > 1 else [])


def flow(code):
    index = {addr: i for i, (addr, _) in enumerate(code)}
    after, before = [], [[] for _ in code]
    everywhere = list(range(len(code)))  # for an unknown target
    for i, (_, text) in enumerate(code):
        op = split(text)[0]
        guarded = bool(PREDICATE.match(text))
        ahead = [i + 1] if i + 1 < len(code) else []
        if op.startswith(("BRA", "JMP", "CALL")):
            m = re.findall(r"0x([0-9a-f]+)", text)
            target = index.get(int(m[-1], 16)) if m else None
            both = guarded or op.startswith("CALL") or ".DIV" in op or ".CONV" in op or re.search(r"\bU?P\d", text)
            ahead = everywhere if target is None else [target] + (ahead if both else [])
        elif op.startswith("BRX"):
            ahead = everywhere
        elif op.startswith(("EXIT", "RET", "KILL")):
            ahead = ahead if guarded else []
        after.append(ahead)
    for i, targets in enumerate(after):
        for j in targets:
            before[j].append(i)
    return after, before


def effect(text):
    """(registers written, registers read, arguments read) of an instruction that computes an address."""
    op, args = split(text)
    if not args or op.startswith(NO_RESULT) or "SETP" in op:
        return (), (), ()
    i = 0
    while i < len(args) and re.fullmatch(r"!?U?PT?\d*", args[i]):
        i += 1
    m = re.fullmatch(r"(UR|R)(\d+)", args[i]) if i < len(args) else None
    if not m:
        return (), (), ()
    count = 4 if ".128" in op else 2 if ".64" in op or "WIDE" in op else 1
    written = tuple((m[1], int(m[2]) + j) for j in range(count))
    if re.match(r"(LDG|LD|LDS|LDL|SULD|TLD|SHFL)(\.|$)|ATOM", op):
        return written, (), ()
    rest = " ".join(args[i + 1:])
    return written, tuple((k, int(n)) for k, n in REGISTER.findall(rest)), \
        tuple(int(x, 16) for x in ARGUMENT.findall(rest))


def address_arguments(code, effects, before, at, memo):
    """The kernel arguments that the address of the load can be computed from."""
    text = code[at][1]
    address = (re.search(r"desc\[[^\]]*\]\[(.*?)\]", text) or re.search(r"\[(.*)\]", text))
    if split(text)[0].startswith("LDGSTS"):
        address = re.search(r".*\[(.*?)\]", text)
    result = {int(x, 16) for x in ARGUMENT.findall(address[1])}
    todo = [(at, (k, int(n))) for k, n in REGISTER.findall(address[1])]
    done = set(todo)
    while todo:
        user, register = todo.pop()
        if (user, register) not in memo:
            seen, stack, writers = set(before[user]), list(before[user]), []
            while stack:
                k = stack.pop()
                if register in effects[k][0]:
                    writers.append(k)
                    if not code[k][1].startswith("@"):
                        continue
                for p in before[k]:
                    if p not in seen:
                        seen.add(p)
                        stack.append(p)
            memo[user, register] = writers
        for k in memo[user, register]:
            written, read, arguments = effects[k]
            wide = len(written) > 1 and split(code[k][1])[0].startswith(("LDC", "ULDC"))
            result.update(x + (4 * written.index(register) if wide else 0) for x in arguments)
            for r in read:
                if (k, r) not in done:
                    done.add((k, r))
                    todo.append((k, r))
    return result


def before_wait(code, after, before, wait_once):
    waits = {i for i, (_, text) in enumerate(code) if "ACQBULK" in text}
    only = {}
    if wait_once:
        for w in waits:
            first = w
            while len(before[first]) == 1 and len(after[before[first][0]]) == 1:
                first = before[first][0]
            for p in before[first]:
                if len(after[p]) == 2:
                    only[p] = [first]
    seen, stack = {0}, [0]
    while stack:
        i = stack.pop()
        if i in waits and not code[i][1].startswith("@"):
            continue
        for j in only.get(i, after[i]):
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return waits, sorted(seen)


def main(argv):
    sources = [p.read_text(errors="replace") for d in ("include", "src") for p in sorted((ROOT / d).rglob("*.cu*"))]
    table = {k: offsets(k, names, sources) for k, names in AWAITED.items()}
    unread = {k: set(at) for k, at in table.items()}
    kernels, bad, found = 0, 0, set()
    for symbol, code in functions(sys.stdin):
        name = kernel_name(symbol)
        after, before = flow(code)
        waits, early = before_wait(code, after, before, name in WAIT_ONCE)
        if not waits:
            continue
        kernels += 1
        found.add(name)
        effects, memo = [effect(text) for _, text in code], {}
        early = set(early)
        for i, (_, text) in enumerate(code):
            if not LOAD.match(split(text)[0]) or (i not in early and not unread[name]):
                continue
            hit = address_arguments(code, effects, before, i, memo) & table[name].keys()
            unread[name] -= hit
            if i not in early:
                continue
            if hit:
                bad += 1
                print(f"FAIL {symbol}: {', '.join(table[name][x] for x in sorted(hit))} read before the wait: "
                      f"/*{code[i][0]:04x}*/ {code[i][1]}")
    print(f"{kernels} overlapped copies of {len(found)} listed kernels ({len(AWAITED)} in the list), {bad} early reads")
    missing = sorted(AWAITED.keys() - found)
    if missing:
        print("not in this binary, or without a wait: " + ", ".join(missing))
    if not kernels or (missing and "--all" in argv):
        print("FAIL listed kernels are missing, correct AWAITED")
        bad += 1
    # A listed buffer that no copy of the kernel reads means a wrong offset: the check would be blind to it.
    for name in sorted(found):
        if unread[name] and "--all" in argv:
            print(f"FAIL {name}: no read of {', '.join(table[name][x] for x in sorted(unread[name]))} found")
            bad += 1
    if bad:
        return 1
    print("PASS SASS: no listed buffer is read before the wait (other kernels and buffers are not checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
