"""Pair unconditional and NC-feedback channel samplers on the same focal probes."""
import csv
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1]/"reports/paper-mobile/development"


def main():
    out=BASE/"nc-feedback-projection"
    with (out/"slots.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (BASE/"prefix-channel-sampling/slots.csv").open() as f:
        ref=list(csv.DictReader(f))
    if len(rows)!=640 or len(ref)!=640:
        raise ValueError("Incomplete focal probes")
    for a,b in zip(rows,ref,strict=True):
        if any(a[k]!=b[k] for k in ("speed","scene","step","ue","factual_mbps")) or a["marginal_choice"]!=b["action_32"]:
            raise ValueError("Mismatch in reference rollout or channel draws")
        np.testing.assert_allclose(float(a["marginal_gain"]),float(b["realized_gain_32"]),atol=1e-7)
    draws=np.random.default_rng(811).integers(8,size=(10000,8))
    lines=["# 用上一个时隙的干扰功率修正独立信道采样","",
           "在某个 AP 上一时隙只向一名 NC 用户发射时，其他 UE 收到的该 AP 干扰提供一个方向上的信道投影功率。把它除以已知发射功率和大尺度增益，在各向同性高斯近似下用它修正该链路的平均信道能量。修正按已配置的马尔可夫状态保留概率和已报告的 CSI 相关系数衰减。其他链路保持原分布。动作评分复用同样的 32 对随机信道样本和贪心下游响应。","",
           "|速度|平均修正链路数 / 900|改变的焦点选择 / 160|未修正收益 (Mbps)|修正后收益 (Mbps)|配对差 [95% 区间]|","|---:|---:|---:|---:|---:|---:|"]
    for v in (0,5,15,30):
        vs=[r for r in rows if int(r["speed"])==v]
        values=np.array([np.mean([float(r["gain_difference"]) for r in vs if int(r["scene"])==s]) for s in range(450008,450016)])
        lo,hi=np.percentile(values[draws].mean(1),[2.5,97.5])
        def mean(k):
            return np.mean([float(r[k]) for r in vs])
        changed=sum(r["feedback_choice"]!=r["marginal_choice"] for r in vs)
        lines.append(f"|{v}|{mean('changed_links'):.1f}|{changed}|{mean('marginal_gain'):+.2f}|{mean('feedback_gain'):+.2f}|{values.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]|")
    lines.extend(["","每档区间按八条训练场景成组重抽样，只有一个初始策略训练种子。两种选择都在生成实际信道之前计算。通过单次投影估计方向平均能量，是对条件分布的近似。逐时隙收益只用于配对诊断。","",
                  "复现命令为 `python scripts/diagnose_sequential_credit_ranking.py --feedback-power` 和 `python scripts/report_nc_projection.py`。[逐 UE 结果](slots.csv)"])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
