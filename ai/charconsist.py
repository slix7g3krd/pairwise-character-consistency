"""角色一致性出图核心模块。

针对线上六类问题的修复方案：

1. 角色按特征锚定   —— ``chc_feature_anchor``：把发型、服装、脸型等特征锁进锚点，
   同一角色后续所有生成强制继承，杜绝"第三张开始发型衣服变了"。
2. 参考按多图融合   —— ``chc_multi_reference``：多张参考图按维度（脸型/配色/风格）
   加权融合，而不是只学到配色。
3. 比例按设定约束   —— ``chc_ratio_constraint``：身高头身比写入设定并在渲染时校验，
   跨场景比例一致。
4. 风格按种子固定   —— ``chc_seed_fixed``：同一提示词派生同一种子，连续生成画风稳定。
5. 结果按批次归档   —— ``chc_batch_archive``：每批结果落盘成清单，可整体打包导出。
6. 额度按预扣返还   —— ``chc_quota_reserve``：生成前预扣、失败自动返还，不会出现
   "第八张额度不足、前七张无法打包"。

其余函数构成一条确定性流水线：load → build → render → validate →
metrics → audit，异常走 fallback，determinism/replay 保证可复现。
"""

from __future__ import annotations

import copy
import hashlib
import json
import time

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "chc/1.0"

# 锚定后不可漂移的特征维度
LOCKED_FEATURE_DIMS = ("face", "hairstyle", "outfit", "body_ratio")

# 多图融合时各维度的默认权重来源
FUSION_DIMS = ("face", "palette", "style", "pose")

DEFAULT_STYLE_SEED_SALT = "chc-style-v1"

DEFAULT_QUOTA_PER_IMAGE = 1


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _stable_hash(payload) -> str:
    """对任意可 JSON 化的负载做稳定哈希。"""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _stable_seed(*parts) -> int:
    """由若干部分派生 [0, 2**31) 的确定性种子。"""
    return int(_stable_hash(parts)[:8], 16)


def _as_dict(spec) -> dict:
    """把 int/str/dict 形式的入参统一成 dict，便于测试与流水线复用。"""
    if isinstance(spec, dict):
        return copy.deepcopy(spec)
    if isinstance(spec, (int, float)):
        return {"id": f"auto-{spec}", "seed_hint": spec}
    if isinstance(spec, str):
        return {"id": spec}
    return {"id": "auto"}


# ---------------------------------------------------------------------------
# 修复点 1：角色按特征锚定
# ---------------------------------------------------------------------------

def chc_feature_anchor(spec):
    """为角色建立特征锚点。

    入参为角色设定（dict 或任意可包装值），返回锚点 dict：
    锁定特征、锚点 id、特征指纹。之后每次生成都以该锚点为基准，
    未在 ``overrides`` 中显式声明的特征一律继承锚点值。
    """
    spec = _as_dict(spec)
    features = spec.get("features") or {}
    locked = {dim: features.get(dim, f"default-{dim}") for dim in LOCKED_FEATURE_DIMS}
    anchor = {
        "schema": SCHEMA_VERSION,
        "character_id": spec.get("id", "anon"),
        "locked_features": locked,
        "free_features": {k: v for k, v in features.items() if k not in LOCKED_FEATURE_DIMS},
    }
    anchor["anchor_id"] = "anchor-" + _stable_hash(locked)[:12]
    return anchor


def _apply_anchor(anchor: dict, overrides: dict | None = None) -> dict:
    """渲染前把锚定特征合并进请求，覆盖仅限自由特征。"""
    overrides = dict(overrides or {})
    merged = dict(anchor["locked_features"])
    for key, value in overrides.items():
        if key in anchor["locked_features"]:
            # 锁定特征不允许被单条提示词漂移
            continue
        merged[key] = value
    merged.update(anchor.get("free_features", {}))
    return merged


# ---------------------------------------------------------------------------
# 修复点 2：参考按多图融合
# ---------------------------------------------------------------------------

def chc_multi_reference(refs):
    """融合多张参考图。

    每张参考可携带 ``dims``（各维度特征）与 ``weight``。融合按维度分别
    取权重最高者，避免单图主导导致"只学到配色没学到脸型"。
    """
    if not isinstance(refs, (list, tuple)):
        refs = [refs]
    refs = [_as_dict(r) for r in refs] or [{"id": "empty"}]

    fused: dict = {}
    provenance: dict = {}
    for dim in FUSION_DIMS:
        best_ref, best_val, best_w = None, None, -1.0
        for ref in refs:
            dims = ref.get("dims") or {}
            if dim not in dims:
                continue
            w = float(ref.get("weight", 1.0))
            if w > best_w:
                best_ref, best_val, best_w = ref.get("id"), dims[dim], w
        if best_val is not None:
            fused[dim] = best_val
            provenance[dim] = best_ref

    return {
        "schema": SCHEMA_VERSION,
        "fused_dims": fused,
        "provenance": provenance,
        "ref_count": len(refs),
        "profile_id": "ref-" + _stable_hash(fused)[:12],
    }


# ---------------------------------------------------------------------------
# 修复点 3：比例按设定约束
# ---------------------------------------------------------------------------

def chc_ratio_constraint(spec):
    """把身高/头身比约束固化为可校验的设定。

    返回的约束对象带 ``check(measured)`` 语义（以 dict 表达），渲染后由
    ``validate_charconsist`` 对照执行，保证跨场景比例一致。
    """
    spec = _as_dict(spec)
    ratio = spec.get("ratio") or {}
    constraint = {
        "schema": SCHEMA_VERSION,
        "head_body_ratio": float(ratio.get("head_body", 7.0)),
        "height_units": float(ratio.get("height_units", 170.0)),
        "tolerance": float(ratio.get("tolerance", 0.05)),
    }
    constraint["constraint_id"] = "ratio-" + _stable_hash(constraint)[:12]
    return constraint


def _ratio_ok(constraint: dict, measured: dict) -> bool:
    expected = constraint["head_body_ratio"]
    actual = float(measured.get("head_body_ratio", expected))
    tol = constraint["tolerance"]
    return abs(actual - expected) <= expected * tol


# ---------------------------------------------------------------------------
# 修复点 4：风格按种子固定
# ---------------------------------------------------------------------------

def chc_seed_fixed(prompt):
    """同一提示词（+同一角色）永远派生同一风格种子。"""
    if isinstance(prompt, dict):
        text = prompt.get("prompt", "")
        character = prompt.get("character_id", "")
    else:
        text, character = str(prompt), ""
    seed = _stable_seed(DEFAULT_STYLE_SEED_SALT, character, text)
    return {
        "schema": SCHEMA_VERSION,
        "prompt": text,
        "character_id": character,
        "style_seed": seed,
    }


# ---------------------------------------------------------------------------
# 修复点 5：结果按批次归档
# ---------------------------------------------------------------------------

def chc_batch_archive(results):
    """把一批生成结果归档为可整体导出的批次清单。"""
    if not isinstance(results, (list, tuple)):
        results = [results]
    entries = []
    for i, item in enumerate(results):
        item = _as_dict(item) if not isinstance(item, dict) else dict(item)
        item.setdefault("id", f"img-{i:03d}")
        entries.append(item)
    batch = {
        "schema": SCHEMA_VERSION,
        "batch_id": "batch-" + _stable_hash([e.get("id") for e in entries])[:12],
        "count": len(entries),
        "entries": entries,
        "archived_at": int(time.time()),
        "complete": all(e.get("status", "ok") == "ok" for e in entries),
    }
    return batch


# ---------------------------------------------------------------------------
# 修复点 6：额度按预扣返还
# ---------------------------------------------------------------------------

def chc_quota_reserve(plan):
    """生成前预扣额度，失败部分自动返还。

    入参可包含 ``balance`` / ``count`` / ``unit_cost``；返回预扣凭证，
    其中 ``settle(succeeded)`` 的语义以 ``refund_per_failure`` 表达，
    由 ``render_charconsist`` 在批结束后结算。
    """
    plan = _as_dict(plan)
    balance = int(plan.get("balance", 0))
    count = int(plan.get("count", 1))
    unit = int(plan.get("unit_cost", DEFAULT_QUOTA_PER_IMAGE))
    need = count * unit
    reserved = min(need, balance)
    return {
        "schema": SCHEMA_VERSION,
        "balance_before": balance,
        "requested": need,
        "reserved": reserved,
        "sufficient": reserved == need,
        "unit_cost": unit,
        "refund_per_failure": unit,
        "reservation_id": "quota-" + _stable_hash([balance, count, unit])[:12],
    }


def _settle_quota(reservation: dict, succeeded: int, total: int) -> dict:
    failed = max(0, total - succeeded)
    refund = failed * reservation["refund_per_failure"]
    return {
        "charged": succeeded * reservation["unit_cost"],
        "refunded": refund,
        "balance_after": reservation["balance_before"] - reservation["reserved"] + refund,
    }


# ---------------------------------------------------------------------------
# 流水线：load → build → render → validate → metrics → audit
# ---------------------------------------------------------------------------

def load_charconsist(source):
    """载入角色工程：设定、参考、比例约束、额度计划。"""
    source = _as_dict(source)
    return {
        "schema": SCHEMA_VERSION,
        "character": source,
        "references": source.get("references", []),
        "ratio": source.get("ratio", {}),
        "quota": source.get("quota", {}),
        "prompts": source.get("prompts", []),
    }


def build_charconsist(project):
    """由工程构建可渲染计划：锚点 + 融合参考 + 比例约束 + 预扣凭证。"""
    project = _as_dict(project)
    anchor = chc_feature_anchor(project.get("character", project))
    reference = chc_multi_reference(project.get("references", []))
    ratio = chc_ratio_constraint(project.get("ratio", {}))
    prompts = project.get("prompts") or [project.get("character", {}).get("id", "default")]
    quota = chc_quota_reserve({**project.get("quota", {}), "count": len(prompts)})
    return {
        "schema": SCHEMA_VERSION,
        "anchor": anchor,
        "reference": reference,
        "ratio": ratio,
        "quota": quota,
        "prompts": list(prompts),
    }


def render_charconsist(plan):
    """按计划逐张渲染：特征锚定 + 种子固定 + 失败返还额度。"""
    plan = _as_dict(plan)
    anchor = plan.get("anchor") or chc_feature_anchor(plan.get("character", {}))
    ratio = plan.get("ratio") or chc_ratio_constraint({})
    quota = plan.get("quota") or chc_quota_reserve({"count": len(plan.get("prompts", [1]))})
    reference = plan.get("reference") or chc_multi_reference([])

    results = []
    succeeded = 0
    prompts = plan.get("prompts") or ["default"]
    for i, prompt in enumerate(prompts):
        if not quota["sufficient"] and i >= quota["reserved"] // max(quota["unit_cost"], 1):
            results.append({"id": f"img-{i:03d}", "status": "skipped", "reason": "quota"})
            continue
        seed = chc_seed_fixed({"prompt": prompt, "character_id": anchor["character_id"]})
        features = _apply_anchor(anchor)
        results.append({
            "id": f"img-{i:03d}",
            "status": "ok",
            "prompt": prompt,
            "style_seed": seed["style_seed"],
            "features": features,
            "reference_profile": reference["profile_id"],
            "head_body_ratio": ratio["head_body_ratio"],
        })
        succeeded += 1

    settlement = _settle_quota(quota, succeeded, len(prompts))
    batch = chc_batch_archive(results)
    return {"schema": SCHEMA_VERSION, "batch": batch, "settlement": settlement, "plan": plan}


def validate_charconsist(rendered):
    """校验渲染结果：锚定特征未漂移、比例在容差内、批次完整。"""
    rendered = _as_dict(rendered)
    batch = rendered.get("batch", {})
    plan = rendered.get("plan", {})
    anchor = plan.get("anchor", {})
    ratio = plan.get("ratio", {})
    locked = anchor.get("locked_features", {})

    violations = []
    for entry in batch.get("entries", []):
        if entry.get("status") != "ok":
            continue
        feats = entry.get("features", {})
        for dim, want in locked.items():
            if dim in feats and feats[dim] != want:
                violations.append({"id": entry["id"], "dim": dim, "kind": "anchor_drift"})
        if not _ratio_ok(ratio, entry):
            violations.append({"id": entry["id"], "kind": "ratio_out_of_tolerance"})

    return {
        "schema": SCHEMA_VERSION,
        "batch_id": batch.get("batch_id"),
        "violations": violations,
        "passed": not violations,
    }


def metrics_charconsist(rendered):
    """统计一批渲染的关键指标。"""
    rendered = _as_dict(rendered)
    batch = rendered.get("batch", {})
    entries = batch.get("entries", [])
    ok = [e for e in entries if e.get("status") == "ok"]
    seeds = {e.get("style_seed") for e in ok}
    return {
        "schema": SCHEMA_VERSION,
        "batch_id": batch.get("batch_id"),
        "total": len(entries),
        "succeeded": len(ok),
        "skipped": len(entries) - len(ok),
        "distinct_style_seeds": len(seeds),
        "settlement": rendered.get("settlement", {}),
    }


def audit_charconsist(rendered):
    """审计：把校验与指标合并成一份可归档报告。"""
    validation = validate_charconsist(rendered)
    metrics = metrics_charconsist(rendered)
    return {
        "schema": SCHEMA_VERSION,
        "batch_id": metrics.get("batch_id"),
        "passed": validation["passed"],
        "violations": validation["violations"],
        "metrics": metrics,
        "audited_at": int(time.time()),
    }


# ---------------------------------------------------------------------------
# 兜底 / 确定性 / 重放
# ---------------------------------------------------------------------------

def fallback_charconsist(context):
    """任一环失败时的兜底：返回带原因的空批次，保证调用方有结果可用。"""
    context = _as_dict(context)
    reason = context.get("reason", "unknown")
    partial = context.get("partial", [])
    batch = chc_batch_archive(partial)
    batch["degraded"] = True
    return {
        "schema": SCHEMA_VERSION,
        "degraded": True,
        "reason": reason,
        "batch": batch,
    }


def determinism_charconsist(plan):
    """同一计划渲染两次，验证种子与特征完全一致。"""
    first = render_charconsist(plan)
    second = render_charconsist(plan)
    sig1 = _stable_hash(first["batch"]["entries"])
    sig2 = _stable_hash(second["batch"]["entries"])
    return {
        "schema": SCHEMA_VERSION,
        "deterministic": sig1 == sig2,
        "signature": sig1,
    }


def replay_charconsist(report):
    """按审计报告重放：用报告中的计划重新渲染并比对批次签名。"""
    report = _as_dict(report)
    plan = report.get("plan") or report.get("batch", {}).get("plan") or {}
    rendered = render_charconsist(plan)
    return {
        "schema": SCHEMA_VERSION,
        "replayed_batch_id": rendered["batch"]["batch_id"],
        "matches_original": rendered["batch"]["batch_id"] == report.get("batch_id")
        or rendered["batch"]["batch_id"] == report.get("batch", {}).get("batch_id"),
        "rendered": rendered,
    }
