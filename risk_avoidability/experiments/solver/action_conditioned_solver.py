# -*- coding: utf-8 -*-
"""动作条件求解器（Stage 3）：固定同一个 u，跨全部轨迹假设评估，再比较动作。

核心公式（与总控第 4、5 条一致）
-------------------------------
    h_k(u) = Pr[C(τ,u) | D_k]          # 按模态内样本的碰撞比例
    P_hit(u) = Σ_k p_k h_k(u) + r_u(u) # 0 ≤ r_u(u) ≤ p_u
    A_c = 1 - min_{u∈U_c} P_hit(u)
    A_e = 1 - min_{u∈U_e} P_hit(u)

多参与者：同一 ego 动作下，对每个相关参与者算自己的 P_hit_j(u)，场景级用
`1 - Π(1 - P_hit_j)`（独立近似，**不把 pair 概率相加**），per-pair 结果只作诊断。
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .actions import action_cost, build_actionset
from .analytic_contact import (mode_contact_probability,
                               unknown_contact_probability)
from .hypotheses import from_batch, from_ghosts, group
from .primitives import (contact_2p5d, contacts_with, current_contact,
                        footprint_2p5d, rollout)
from .types import (PHASE_LABELS, SOLVER_VERSION, Action, ActionRisk, ActionSet,
                    AvoidabilityResult, PhaseDecision, TrajectoryHypothesis)


class SolverError(ValueError):
    pass


def _r_u(p_u: float, action: Action, policy: str,
         evidence: Optional[Dict[str, Any]],
         reach_p: Optional[float] = None) -> Tuple[float, Optional[str]]:
    """未知风险 r_u：p_u 乘以"给定未命中仍会接触"的条件概率。

    policy:
      * `reachability`（默认）：`r_u = p_u · P(contact | miss)`，后者由可达集
        几何积分给出（见 analytic_contact.unknown_contact_probability）。
      * `upper_bound`：`r_u = p_u`，把未命中全部算作碰撞。形式上是合法上界，
        但会让 A_e ≤ 1−p_u，在 p_u 较大的场景（rounD 实测 0.5）下**每帧必判
        occurrence**，四级分级失效。保留它只为做消融对照。
      * `calibrated`：按动作类别的标定系数缩放，需带 evidence/version。
    """
    p_u = max(0.0, min(1.0, float(p_u)))
    if policy == "reachability":
        if reach_p is None:
            return p_u, "unknown_policy=reachability 但未提供可达集接触概率，回退上界"
        return max(0.0, min(p_u, p_u * float(reach_p))), None
    if policy == "upper_bound":
        return p_u, None
    if policy == "calibrated":
        if not evidence or not evidence.get("version"):
            return p_u, "unknown_policy=calibrated 但缺少 evidence/version，回退保守上界"
        scale = float(evidence.get("scale_by_kind", {}).get(action.kind, 1.0))
        return max(0.0, min(1.0, p_u * scale)), None
    return p_u, "未知的 unknown_policy=%r，回退保守上界" % policy


def _participant_risk_analytic(action_result, hyps: List[TrajectoryHypothesis],
                               dims_ego) -> Dict[str, Any]:
    """解析估计量：对每个模态做高斯积分，概率按 p_k 加权。

    与 MC 版本返回同一契约，但 h_k 是连续值、无随机性、无分辨率下界。
    Δv 用模态均值轨迹在期望首次接触时刻处估计（MC 版用样本，但样本差分本身
    就有伪速度问题，均值轨迹更稳）。
    """
    dt = float(action_result["dt"])
    speeds = action_result.get("speeds") or []
    poses = action_result["poses"]
    known = 0.0
    h_by_mode: Dict[str, float] = {}
    worst_first = None
    dv_list: List[float] = []
    dv_long: List[float] = []
    dv_lat: List[float] = []
    for h in hyps:
        prof = (h.provenance or {}).get("cov_profile")
        r = mode_contact_probability(
            poses, dims_ego, h.xy, h.dimensions, dt,
            sigma_m=float(h.sigma_m), cov_profile=prof,
            other_yaw0=float((h.provenance or {}).get("yaw0", 0.0)))
        pk = float(r["p"])
        h_by_mode[h.hypothesis_id] = pk
        known += float(h.prob) * pk
        fc = r["first_contact_s"]
        if fc is not None and pk > 1e-6:
            if worst_first is None or fc < worst_first:
                worst_first = fc
            idx = max(0, min(int(round(fc / dt)) - 1, len(poses) - 1))
            pos = poses[idx]
            sp = float(speeds[min(idx, len(speeds) - 1)]) if speeds else 0.0
            yaw = math.atan2(pos[0, 2], pos[2, 2])
            v_e = np.array([sp * math.sin(yaw), sp * math.cos(yaw)])
            m_idx = max(0, min(idx, len(h.xy) - 1))
            m_prev = max(0, m_idx - 1)
            dxy = np.array([float(h.xy[m_idx][0]) - float(h.xy[m_prev][0]),
                            float(h.xy[m_idx][1]) - float(h.xy[m_prev][1])])
            v_o = dxy / dt if (m_idx > 0 and np.linalg.norm(dxy) > 1e-9) else np.zeros(2)
            rel = v_e - v_o
            fwd = np.array([math.sin(yaw), math.cos(yaw)])
            left = np.array([math.cos(yaw), -math.sin(yaw)])
            # 按模态概率加权计入严重度样本（权重通过重复不现实，故记权重对）
            dv_list.append(float(np.linalg.norm(rel)))
            dv_long.append(float(abs(rel @ fwd)))
            dv_lat.append(float(abs(rel @ left)))
    return {"known_hit": min(1.0, known), "h_by_mode": h_by_mode,
            "n_samples": 0, "first_contact_s": worst_first,
            "n_collisions": sum(1 for v in h_by_mode.values() if v > 0.5),
            "collision_dv": dv_list, "collision_dv_long": dv_long,
            "collision_dv_lat": dv_lat, "estimator": "analytic"}


def _participant_risk(action_result, hyps: List[TrajectoryHypothesis], p_u: float,
                      rng, samples_per_mode: int,
                      samples_by_hyp: Optional[Dict[int, List[List[List[float]]]]] = None
                      ) -> Dict[str, Any]:
    """单个参与者在**同一个动作**下的命中概率（模态内按样本比例）。

    `samples_by_hyp` 让所有候选动作共享同一组分布内样本：否则 U_c 与其 U_e
    副本会抽到不同样本，可能出现 A_c > A_e（U_c⊆U_e 被数值噪声破坏）。
    """
    known = 0.0
    h_by_mode: Dict[str, float] = {}
    n_samples = 0
    worst_first = None
    dv_list: List[float] = []
    dv_long: List[float] = []
    dv_lat: List[float] = []
    n_collisions = 0
    dt = float(action_result["dt"])
    speeds = action_result.get("speeds") or []
    for h in hyps:
        samples = ((samples_by_hyp or {}).get(id(h))
                   or h.as_samples(int(samples_per_mode), rng))
        hit = 0
        first = None
        for s in samples:
            c = contacts_with(action_result["poses"], action_result["dims"], s,
                              h.dimensions, dt=dt,
                              horizon_s=action_result["horizon_s"])
            n_samples += 1
            if c["contact"]:
                hit += 1
                n_collisions += 1
                if first is None or (c["first_contact_s"] is not None
                                     and first > c["first_contact_s"]):
                    first = c["first_contact_s"]
                # 接触时刻的 Δv：ego 速度（rollout 速度剖面）vs 对方**均值轨迹**切向速度。
                # 不能用蒙特卡洛样本 s 的两点差分：as_samples 的逐帧扰动会让
                # 相邻点差出 10~100 m/s 的假速度，严重度会被灌到饱和。
                idx = int(c.get("first_index") or 0)
                idx = max(0, min(idx, len(s) - 1))
                pos = action_result["poses"][min(idx, len(action_result["poses"]) - 1)]
                sp = float(speeds[min(idx, len(speeds) - 1)]) if speeds else 0.0
                v_e = np.array([sp * math.sin(math.atan2(pos[0, 2], pos[2, 2])),
                                0.0,
                                sp * math.cos(math.atan2(pos[0, 2], pos[2, 2]))])
                m_idx = max(0, min(idx, len(h.xy) - 1))
                m_prev = max(0, m_idx - 1)
                dxy = np.array([float(h.xy[m_idx][0]) - float(h.xy[m_prev][0]),
                                float(h.xy[m_idx][1]) - float(h.xy[m_prev][1])])
                v_o = dxy / dt if (m_idx > 0 and np.linalg.norm(dxy) > 1e-9) else np.zeros(2)
                rel = np.array([v_e[0] - v_o[0], v_e[2] - v_o[1]])
                yaw = math.atan2(pos[0, 2], pos[2, 2])
                fwd = np.array([math.sin(yaw), math.cos(yaw)])
                left = np.array([math.cos(yaw), -math.sin(yaw)])
                dv = float(np.linalg.norm(rel))
                dv_list.append(dv)
                dv_long.append(float(abs(rel @ fwd)))
                dv_lat.append(float(abs(rel @ left)))
        ratio = float(hit) / float(max(1, len(samples)))
        h_by_mode[h.hypothesis_id] = ratio
        known += float(h.prob) * ratio
        if first is not None and (worst_first is None or first < worst_first):
            worst_first = first
    return {"known_hit": min(1.0, known), "h_by_mode": h_by_mode,
            "n_samples": n_samples, "first_contact_s": worst_first,
            "n_collisions": n_collisions, "collision_dv": dv_list,
            "collision_dv_long": dv_long, "collision_dv_lat": dv_lat}


def _scene_p_hit(per_participant: Dict[int, float]) -> float:
    if not per_participant:
        return 0.0
    prod = 1.0
    for v in per_participant.values():
        prod *= (1.0 - max(0.0, min(1.0, float(v))))
    return float(1.0 - prod)


def solve(ctx, batches: Dict[int, Any], params: Dict[str, Any],
          horizon_s: float = 4.0, dt: float = 0.1, epsilon: float = 0.05,
          samples_per_mode: int = 4, seed: int = 0,
          unknown_policy: str = "reachability",
          unknown_evidence: Optional[Dict[str, Any]] = None,
          ghost_payload: Optional[Dict[str, Any]] = None,
          min_samples: int = 2,
          unknown_aggregation: str = "max",
          estimator: str = "analytic",
          lrp_gate: Optional[Dict[str, Any]] = None) -> AvoidabilityResult:
    """主入口：返回带 version 的完整结果（含诊断与质量标记）。"""
    t_start = time.time()
    ego = int(ctx.ego_id)
    frame = int(ctx.frame)
    ego_state = (ctx.tracks.get(ego) or {}).get(frame)
    if ego_state is None:
        raise SolverError("ego 在当前帧不可见")
    params = dict(params or {})
    params.setdefault("lateral_clearance_margin_m", 0.2)
    n_steps = int(max(1, round(float(horizon_s) / float(dt))))
    if unknown_aggregation not in ("max", "independent"):
        raise SolverError("unknown_aggregation 必须是 max 或 independent：%r"
                          % (unknown_aggregation,))
    if estimator not in ("analytic", "mc"):
        raise SolverError("estimator 必须是 analytic 或 mc：%r" % (estimator,))
    rng = np.random.RandomState(int(seed))
    warnings: List[str] = []
    flags: List[str] = []

    # ---- 收集假设（按参与者）
    hyps_all: List[TrajectoryHypothesis] = []
    p_u_by_agent: Dict[int, float] = {}
    dims_by_agent: Dict[int, Tuple[float, float, float]] = {}
    cls_by_agent: Dict[int, str] = {}
    for agent_id, batch in (batches or {}).items():
        st = (ctx.tracks.get(int(agent_id)) or {}).get(frame)
        if st is None:
            flags.append("participant_%d_not_visible" % int(agent_id))
            continue
        hs, p_u = from_batch(batch, int(agent_id), st.cls, st.dimensions,
                             float(dt), n_steps, yaw0=float(st.yaw))
        hyps_all.extend(hs)
        p_u_by_agent[int(agent_id)] = float(p_u)
        dims_by_agent[int(agent_id)] = st.dimensions
        cls_by_agent[int(agent_id)] = st.cls
    # 幽灵来源作为独立伪参与者进入同一动作的碰撞评估。幽灵质量来自 ego 的
    # p_u 预算（runner 用 ego batch 的 p_u 缩放 GhostSet），因此这里伪参与者
    # 的 p_u 固定为 0，避免再按参与者 r_u 重复计一次；剩余预算 residual_unknown
    # 作为场景级未知质量单独加入。
    ghost_hyps = from_ghosts(ghost_payload, float(dt), n_steps,
                             src_dt=(ghost_payload or {}).get("dt"))
    for h in ghost_hyps:
        hyps_all.append(h)
        p_u_by_agent[int(h.agent_id)] = 0.0
        dims_by_agent[int(h.agent_id)] = h.dimensions
        cls_by_agent[int(h.agent_id)] = h.cls
    ghost_residual = max(0.0, min(1.0, float((ghost_payload or {}).get("residual_unknown") or 0.0)))
    if not batches and not ghost_hyps:
        # 没有预测 → 退化：只做"当前帧是否已接触"的判定，不输出 safe
        flags.append("no_prediction_batches")
        impact = any(contact_2p5d(ego_state, st)
                     for st in (tr.get(frame) for tr in ctx.tracks.values()) if st is not None
                     and st.track_id != ego)
        res = AvoidabilityResult(ego_id=ego, frame=frame, horizon_s=horizon_s, dt=dt,
                                 epsilon=epsilon, p_hit0=1.0, p_hit_min_uc=1.0,
                                 p_hit_min_ue=1.0, a_c=0.0, a_e=0.0,
                                 phase=("impact" if impact else "occurrence"),
                                 phase_reason="没有预测输入：证据不足，按最保守处置",
                                 quality_flags=flags + ["degraded_no_evidence"])
        return res

    # ---- 当前帧是否已经接触（impact 优先）
    impact_pairs = []
    for tid, tr in ctx.tracks.items():
        st = tr.get(frame)
        if st is None or int(tid) == ego:
            continue
        if contact_2p5d(ego_state, st):
            impact_pairs.append(int(tid))

    # ---- 动作集
    aset = build_actionset(ego_state, hyps_all, params, horizon_s, dt)
    if not aset.check_subset():
        flags.append("uc_not_subset_ue")
    # ---- 逐个动作评估（固定 u，跨全部假设）
    by_agent = group(hyps_all)
    # 同一组分布内样本供所有候选动作复用：U_c 与它的 U_e 副本必须同分布，
    # 否则蒙特卡洛噪声会让 min_{U_e} 反而高于 min_{U_c}，破坏 A_c≤A_e。
    samples_by_hyp = ({} if estimator == "analytic"
                      else {id(h): h.as_samples(int(samples_per_mode), rng)
                            for h in hyps_all})
    action_risks: List[ActionRisk] = []
    ego_vel = (ego_state.velocity[0], 0.0, ego_state.velocity[1])
    cached_per_agent: Dict[str, Dict[int, Dict[str, Any]]] = {}

    def _eval_action(action: Action, tag: str) -> ActionRisk:
        r = rollout(ego_state.pose if hasattr(ego_state, "pose") else _pose_of(ego_state),
                    ego_vel, action, horizon_s, dt, params, dims=ego_state.dimensions)
        r["dt"] = dt
        r["horizon_s"] = horizon_s
        per_agent_p: Dict[int, float] = {}
        per_agent_known: Dict[int, float] = {}
        per_agent_ru: Dict[int, float] = {}
        per_agent_diag: Dict[int, Dict[str, Any]] = {}
        n_samples = 0
        h_all: Dict[str, float] = {}
        dv_all: List[float] = []
        dv_long_all: List[float] = []
        dv_lat_all: List[float] = []
        n_coll = 0
        first_s = None
        for agent_id, hs in by_agent.items():
            p_u_j = p_u_by_agent.get(int(agent_id), 1.0)
            reach_p = None
            if unknown_policy == "reachability" and p_u_j > 1e-9:
                st_j = (ctx.tracks.get(int(agent_id)) or {}).get(frame)
                if st_j is not None:
                    reach_p = float(unknown_contact_probability(
                        r["poses"], ego_state.dimensions,
                        (float(st_j.position[0]), float(st_j.position[1])),
                        (float(st_j.velocity[0]), float(st_j.velocity[1])),
                        st_j.dimensions, dt,
                        a_max=float(params.get("a_max_unknown_mps2", 4.0)),
                        agent_yaw=float(st_j.yaw))["p"])
            r_u_j, note = _r_u(p_u_j, action, unknown_policy, unknown_evidence,
                               reach_p=reach_p)
            if note:
                warnings.append(note)
            if estimator == "analytic":
                hit = _participant_risk_analytic(r, hs, ego_state.dimensions)
            else:
                hit = _participant_risk(r, hs, p_u_j, rng, samples_per_mode,
                                        samples_by_hyp=samples_by_hyp)
            p_j = min(1.0, hit["known_hit"] + r_u_j)
            per_agent_p[int(agent_id)] = p_j
            per_agent_known[int(agent_id)] = float(min(1.0, hit["known_hit"]))
            per_agent_ru[int(agent_id)] = float(max(0.0, min(1.0, r_u_j)))
            per_agent_diag[int(agent_id)] = {
                "known_hit": round(hit["known_hit"], 6), "p_u": round(p_u_j, 6),
                "r_u": round(r_u_j, 6), "p_hit": round(p_j, 6),
                "first_contact_s": hit["first_contact_s"],
                "n_samples": hit["n_samples"]}
            h_all.update({str(agent_id) + ":" + k: v for k, v in hit["h_by_mode"].items()})
            n_samples += hit["n_samples"]
            dv_all.extend(hit["collision_dv"])
            dv_long_all.extend(hit["collision_dv_long"])
            dv_lat_all.extend(hit["collision_dv_lat"])
            n_coll += int(hit["n_collisions"])
            if hit["first_contact_s"] is not None:
                first_s = (hit["first_contact_s"] if first_s is None
                           else min(first_s, hit["first_contact_s"]))
        known_scene = _scene_p_hit(per_agent_known)
        if unknown_aggregation == "max":
            # 未知分支取"最坏单个参与者"，不相乘：每个 p_u 是同一个域内不确定性的
            # 上界，按独立事件连乘会随参与者数量线性膨胀（5 辆车 ×3% → 14%），
            # 让相态被"场景里有几辆车"决定，而不是被碰撞几何决定。
            unknown_mass = max(per_agent_ru.values()) if per_agent_ru else 0.0
            if ghost_residual > 0.0:
                unknown_mass = 1.0 - (1.0 - unknown_mass) * (1.0 - ghost_residual)
            p_scene = min(1.0, known_scene + unknown_mass)
        else:
            p_scene = _scene_p_hit(per_agent_p)
            if ghost_residual > 0.0:
                p_scene = 1.0 - (1.0 - p_scene) * (1.0 - ghost_residual)
            unknown_mass = _scene_p_hit(per_agent_ru)
            if ghost_residual > 0.0:
                unknown_mass = 1.0 - (1.0 - unknown_mass) * (1.0 - ghost_residual)
        unknown_contrib = max(0.0, float(p_scene) - float(known_scene))
        return ActionRisk(action=action, p_hit=p_scene,
                          known_hit=float(known_scene),
                          unknown_risk=float(unknown_contrib),
                          unknown_mass=float(unknown_mass),
                          h_by_mode=h_all, n_samples=n_samples,
                          per_participant=per_agent_p,
                          cost=action_cost(action, params),
                          feasible_uc=any(a.action_id == action.action_id for a in aset.uc),
                          feasible_ue=any(a.action_id == action.action_id for a in aset.ue),
                          n_collisions=int(n_coll),
                          collision_dv_mean=(float(np.mean(dv_all)) if dv_all else None),
                          collision_dv_max=(float(np.max(dv_all)) if dv_all else None),
                          collision_dv_long_mean=(float(np.mean(dv_long_all))
                                                  if dv_long_all else None),
                          collision_dv_lat_mean=(float(np.mean(dv_lat_all))
                                                 if dv_lat_all else None),
                          first_contact_s=first_s)

    # u0
    u0_risk = _eval_action(aset.u0, "u0")
    u0_risk.action.set_name = "u0"
    # u0 必须进入 action_risks，MPC 的 safe→normal_keep 才能找到"保持"动作；
    # 旧实现只在局部算 p_hit0，choose_action 里 u0 永远是 None。
    action_risks.append(u0_risk)
    for a in aset.ue:
        action_risks.append(_eval_action(a, "ue"))
    for a in aset.uc:
        if not any(x.action.action_id == a.action_id for x in action_risks):
            action_risks.append(_eval_action(a, "uc"))
    # 去重（U_c 被补进 U_e 的情况）
    uniq: Dict[str, ActionRisk] = {}
    for r in action_risks:
        uniq.setdefault(r.action.action_id, r)
    action_risks = list(uniq.values())
    ue_risks = [r for r in action_risks if r.action.set_name == "ue"]
    uc_risks = [r for r in action_risks if r.action.set_name == "uc"]

    def _best(rs: List[ActionRisk]) -> Optional[ActionRisk]:
        return min(rs, key=lambda x: x.p_hit) if rs else None

    best_uc, best_ue = _best(uc_risks), _best(ue_risks)
    p_hit0 = float(u0_risk.p_hit)
    p_min_uc = float(best_uc.p_hit) if best_uc else 1.0
    p_min_ue = float(best_ue.p_hit) if best_ue else 1.0
    a_c = 1.0 - p_min_uc
    a_e = 1.0 - p_min_ue

    # ---- 相态（互斥优先级）
    # 机会约束 P_hit≤ε 只有在 ε 不低于"不可约的未知质量"时才可能成立；否则任何动作
    # 都因 r_u>ε 而"不可证"，相态被参与者数量/模型不确定度决定而不是被几何决定。
    # 因此有效阈值取 max(ε_policy, u0 的场景未知质量)，并显式标记被地板抬高。
    eps_policy = float(epsilon)
    # 只有"模型仍然有信息"时，地板才代表不可约不确定性；未知质量过半说明预测本身
    # 不提供证据，此时不能把 ε 抬到未知质量上（否则 p_hit0=1、ε=1 会误判 safe）。
    UNKNOWN_FLOOR_CAP = 0.5
    _u0_unknown = float(u0_risk.unknown_mass)
    if _u0_unknown <= UNKNOWN_FLOOR_CAP:
        eps_eff = max(eps_policy, _u0_unknown)
    else:
        eps_eff = eps_policy
        flags.append("unknown_dominates")
    if eps_eff > eps_policy + 1e-12:
        flags.append("epsilon_floored_by_unknown")
    phase, reason, aeb, no_chance, chosen = decide_phase(
        p_hit0=p_hit0, a_c=a_c, a_e=a_e, epsilon=float(eps_eff),
        impact_pairs=impact_pairs, uc_risks=uc_risks, ue_risks=ue_risks,
        u0=u0_risk, lrp_gate=lrp_gate)
    # 拒绝原因（供前端/实验指标；不改变数值）
    for r in action_risks:
        if r.action.set_name == "uc" and r.p_hit > float(eps_eff) + 1e-12:
            r.reject_reason = "uc_exceeds_epsilon"
        elif chosen is not None and r.action.action_id == chosen.action.action_id:
            r.reject_reason = None
        elif r.action.set_name == "ue":
            r.reject_reason = "emergency_only" if aeb else "higher_cost_or_risk"
        else:
            r.reject_reason = "not_selected"
    n_hyps = len(hyps_all)
    if n_hyps < int(min_samples):
        flags.append("insufficient_samples")
    if estimator == "mc" and int(samples_per_mode) <= 1:
        flags.append("single_sample_per_mode")
    if any(h.degenerate for h in hyps_all):
        flags.append("degenerate_mode_distribution")
    if unknown_policy == "calibrated" and not (unknown_evidence or {}).get("version"):
        flags.append("uncalibrated_unknown")
    # ε 小于未知质量时，"不可证"是结构性的：显式标出来，避免把 occurrence 误读成
    # "预测到必撞"。
    if float(u0_risk.unknown_mass) > float(epsilon) + 1e-12:
        flags.append("unknown_mass_above_epsilon")
    escalate_flags = {"insufficient_samples", "no_prediction_batches",
                      "numerical_error", "uncalibrated_unknown", "uc_not_subset_ue"}
    degraded = any(f in escalate_flags for f in flags)
    if degraded and phase == "safe":
        # 证据不足/退化时不得输出安全：保守升到 warning
        phase = "warning"
        reason += "；证据不足（%s），按保守策略升级为 warning" % ",".join(flags)
        flags.append("safe_escalated_due_to_degraded")
    result = AvoidabilityResult(
        solver_version=SOLVER_VERSION, ego_id=ego, frame=frame,
        horizon_s=float(horizon_s), dt=float(dt), epsilon=float(epsilon),
        p_hit0=p_hit0, p_hit_min_uc=p_min_uc, p_hit_min_ue=p_min_ue,
        a_c=a_c, a_e=a_e, best_uc=best_uc, best_ue=best_ue,
        best_emergency=best_ue, action_risks=action_risks, _u0_risk=u0_risk,
        phase=phase, phase_reason=reason, aeb=bool(aeb),
        no_chance_feasible=bool(no_chance),
        unknown_policy=unknown_policy, unknown_evidence=unknown_evidence,
        aggregation=("independent_known+max_unknown" if unknown_aggregation == "max"
                     else "independent_no_hit_product"),
        unknown_aggregation=unknown_aggregation,
        per_participant={int(k): v for k, v in
                         (best_ue.per_participant.items() if best_ue else [])},
        quality_flags=flags, warnings=warnings,
        diagnostics={"solve_ms": round((time.time() - t_start) * 1e3, 2),
                     "estimator": estimator,
                     "epsilon_policy": round(float(eps_policy), 6),
                     "epsilon_effective": round(float(eps_eff), 6),
                     "epsilon_floored_by_unknown": bool(eps_eff > eps_policy + 1e-12),
                     "unknown_aggregation": unknown_aggregation,
                     "pair_diagnostics": _pair_diagnostics(u0_risk, uc_risks, ue_risks),
                     "n_actions": len(action_risks), "n_uc": len(uc_risks),
                     "n_ue": len(ue_risks), "n_hypotheses": n_hyps,
                     "samples_per_mode": int(samples_per_mode),
                     "n_samples": int(sum(r.n_samples for r in action_risks)),
                     "uc_subset_ue": bool(aset.check_subset()),
                     "action_set_notes": list(aset.notes),
                     "impact_pairs": impact_pairs,
                     "ghosts": len(ghost_hyps),
                     "ghost_mass": round(float((ghost_payload or {}).get("total_mass") or 0.0), 6),
                     "ghost_residual_unknown": ghost_residual,
                     # 当前帧 2.5D footprint（地面多边形 + 高度区间）；预测期仍用 OBB-SAT
                     "footprint_2p5d": {
                         "ego": footprint_2p5d(ego_state),
                         "participants": {
                             str(int(pid)): footprint_2p5d(st)
                             for pid, st in ((pid, (ctx.tracks.get(int(pid)) or {}).get(frame))
                                             for pid in (batches or {}))
                             if st is not None}},
                     "chosen_action": (None if chosen is None else chosen.action.to_dict()),
                     "best_uc_action": None if best_uc is None else best_uc.action.action_id,
                     "best_ue_action": None if best_ue is None else best_ue.action.action_id,
                     "p_hit_by_action": {r.action.action_id: round(r.p_hit, 6)
                                         for r in action_risks}})
    return result


def _pair_diagnostics(u0: ActionRisk, uc: List[ActionRisk],
                      ue: List[ActionRisk]) -> Dict[str, Any]:
    """每个参与者的诊断值（**不是**场景联合结果，字段里明确标注）。"""
    agents = set(u0.per_participant)
    for r in list(uc) + list(ue):
        agents |= set(r.per_participant)
    out: Dict[str, Any] = {}
    for a in sorted(agents):
        p0 = float(u0.per_participant.get(a, 1.0))
        ac = 1.0 - min([float(r.per_participant.get(a, 1.0)) for r in uc] or [1.0])
        ae = 1.0 - min([float(r.per_participant.get(a, 1.0)) for r in ue] or [1.0])
        out[str(a)] = {"p_hit0": round(p0, 6), "a_c": round(ac, 6), "a_e": round(ae, 6),
                       "kind": "pair_diagnostic",
                       "note": "单参与者诊断，不是场景联合概率；场景级见 aggregation"}
    return out


def _pose_of(state) -> np.ndarray:
    from .primitives import pose_from_xz_yaw
    return pose_from_xz_yaw(state.position[0], state.position[1], state.yaw)


def decide_phase(p_hit0: float, a_c: float, a_e: float, epsilon: float,
                 impact_pairs: Sequence[int], uc_risks: Sequence[ActionRisk],
                 ue_risks: Sequence[ActionRisk], u0: ActionRisk,
                 lrp_gate: Optional[Dict[str, Any]] = None
                 ) -> Tuple[str, str, bool, bool, Optional[ActionRisk]]:
    """互斥优先级：impact > safe > warning > danger > occurrence。

    `lrp_gate` 是知识图谱给出的"物理制动边界"第二通道。它不改变接触概率，
    只否决一条结论：**边界在近若干帧持续存在时，p_hit0≤ε 不再足以判 safe**。
    这样"安全"是两条必要条件同时成立，而不是单一统计量低于阈值。

    `lrp_gate` 形如 {"block": bool, "hits": int, "window": int,
                     "tau": float, "earliest_s": float|None}。
    返回 (phase, reason, aeb, no_chance_feasible, chosen_action)。
    """
    eps = float(epsilon)
    gate = lrp_gate or {}
    blocked = bool(gate.get("block"))
    if impact_pairs:
        return ("impact", "已发生实际接触（impact 优先于其他相态）：%s" % list(impact_pairs),
                True, False, None)
    if p_hit0 <= eps + 1e-12 and not blocked:
        return "safe", "p_hit0=%.4f ≤ ε=%.3f（无干预即可接受）" % (p_hit0, eps), False, False, u0
    if p_hit0 <= eps + 1e-12 and blocked:
        # 统计口径说"可接受"，但图上存在可执行的制动边界：不得给出 safe，
        # 按 warning/danger 的动作选择继续走，理由里点明是哪条通道否决的。
        _head = ("p_hit0=%.4f ≤ ε=%.3f，但 LRP 边界在近 %d 帧中 %d 帧越过 %.2f"
                 "（最早 %.2fs）：判据不得给出安全"
                 % (p_hit0, eps, int(gate.get("window") or 1),
                    int(gate.get("hits") or 0), float(gate.get("tau") or 0.0),
                    float(gate.get("earliest_s") or float("nan"))))
    else:
        _head = ""
    feasible = [r for r in uc_risks if r.p_hit <= eps + 1e-12]
    if feasible:
        best = min(feasible, key=lambda r: r.cost)
        if a_c >= 1.0 - eps:
            _r = "p_hit0=%.4f > ε，但存在舒适动作使 P_hit≤ε（A_c=%.4f）" % (p_hit0, a_c)
            return ("warning", (_head + "；" + _r) if _head else _r,
                    False, False, best)
        _r = "p_hit0=%.4f > ε，舒适动作仍需 A_c=%.4f < 1−ε（紧急可避）" % (p_hit0, a_c)
        return ("danger", (_head + "；" + _r) if _head else _r, False, False, best)
    # 没有满足机会约束的候选动作 → 最低风险紧急动作 + AEB
    emergency = min(ue_risks, key=lambda r: r.p_hit) if ue_risks else None
    if a_e < 1.0 - eps:
        _r = "A_e=%.4f < 1−ε：紧急可避不可证（不等于事故必然发生）" % a_e
        return ("occurrence", (_head + "；" + _r) if _head else _r,
                True, True, emergency)
    # U_e 里存在满足机会约束的动作：这是紧急可避，不是“无机会可行”。
    # AEB/no_chance 只应在确实没有任何可行动作时置 True。
    _r = "无舒适动作满足 P_hit≤ε；退回最低风险紧急动作（A_e=%.4f，紧急可避）" % a_e
    return ("danger", (_head + "；" + _r) if _head else _r, False, False, emergency)
