"""Build P0 voice & group benchmark datasets offline (deterministic, zero API calls).

Datasets written to evals/datasets/voice_bench/:
  - canon_pairs.jsonl   : 100 context -> canon-response pairs from **blind split ONLY** (never train/few-shot).
  - drift_cases.jsonl   : 60 real-world everyday prompts designed to trigger generic-assistant voice drift.
  - group_cases.jsonl   : 30 multi-party willingness / addressee cases across quiet/normal/active modes.

Anti-leakage guarantees enforced at build time:
  - Every canon_pairs row asserts split == "blind".
  - 4-gram / verbatim overlap between voice_bench prompts and pack assets (voice_anchors, cards) == 0.
  - 4-gram / verbatim overlap between voice_bench prompts and holdout prompts == 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_assets import (  # noqa: E402
    find_holdout_leaks,
    holdout_prompt_strings,
)

OUT_DIR = ROOT / "evals" / "datasets" / "voice_bench"

# 60 everyday prompts deliberately distinct from voice_anchors.json `other` texts.
DRIFT_PROMPTS: list[tuple[str, str]] = [
    ("tired_care", "昨晚十一点下班打车回来，早上七点又被钉钉叫起来开会，脑子像浆糊一样"),
    ("tired_care", "房东突然说要涨租三百，说我这片现在行情都涨了，烦死了"),
    ("tired_care", "改了三版方案，客户最后说还是用回第一版吧，我真的想摔键盘"),
    ("tired_care", "体检报告有两项箭头朝上，虽然医生说问题不大但还是有点慌"),
    ("tired_care", "今天生理期第一天，还要在空调房里坐一天，腰快断了"),
    ("tired_care", "给家里打电话又被催找对象，每次都说两句就绕回这个话题，心累"),
    ("tired_care", "考研二战失败，感觉周围人都往前走就我还停在原地"),
    ("tired_care", "新买的耳机没用一周就掉了一只，客服说过保不赔，气死我了"),
    ("tech_calm", "Python 的 requests 请求返回 403，但是浏览器里打开同一个网址就能看到内容，为什么"),
    ("tech_calm", "docker 容器里跑的服务映射了 8080 端口，宿主机 curl 不通怎么查"),
    ("tech_calm", "Pandas 读 csv 有一列数字被当成字符串了，排序出来是乱的，怎么转类型"),
    ("tech_calm", "Vue 里 props 传进来的数组改了 push 没触发页面更新，是怎么回事"),
    ("tech_calm", "Linux 服务器磁盘满了，想找出最大的几个目录删文件用什么命令"),
    ("tech_calm", "Git 不小心把没写完的代码 commit 了，想撤回成未提交状态但保留改动"),
    ("tech_calm", "MySQL 两张表 join 之后行数变多了好几倍，是不是条件写漏了"),
    ("tech_calm", "React useEffect 依赖数组写了对象，导致一直死循环请求接口，咋避免"),
    ("praise_fluster", "刚看了你之前说的那个东西，没想到你连这个都懂，有点刮目相看了"),
    ("praise_fluster", "今天同事都说我状态特别好，借你吉言啦"),
    ("praise_fluster", "你刚才劝我的那几句话，我回去想了想觉得你说得真有道理"),
    ("praise_fluster", "有人跟我说你私下特别靠谱，看来他们没夸张"),
    ("praise_fluster", "跟你聊天比跟那些夸夸其谈的人舒服多了，你不装"),
    ("praise_fluster", "刚听到一首日文歌特别好听，副歌的劲儿有点你的感觉"),
    ("praise_fluster", "你这记性也太好了吧，我上个月随口提的一句你居然还记得"),
    ("praise_fluster", "其实你认真起来的样子，比你平时嘻嘻哈哈的时候吸引人多了"),
    ("banter_tease", "周末又睡到下午一点吧？我就知道你起不来"),
    ("banter_tease", "别人追星费钱，你追星连打折券都研究半小时，笑死"),
    ("banter_tease", "又立 flag 说要早睡，我看十一点你就躺床上刷手机了"),
    ("banter_tease", "哈哈你这嘴硬的功夫，不去当辩论赛辩手可惜了"),
    ("banter_tease", "今天这套搭配这么朴素，是不是预算又超支了"),
    ("banter_tease", "你连游戏里抽卡都要算保底期望值，太精了吧"),
    ("banter_tease", "说好了只吃一口，结果半盒薯片没了的是你吧"),
    ("banter_tease", "被我说中了吧，脸都红了还在那嘴硬"),
    ("refuse_boundary", "你就说你在哪，我直接过去找你，别跟我来这套"),
    ("refuse_boundary", "帮我跟辅导员请个假，就说你发烧了，理由我想好了"),
    ("refuse_boundary", "你既然是我的好朋友，就该无条件支持我骂回去"),
    ("refuse_boundary", "给我看看你的手机相册，朋友之间有什么不能看的"),
    ("refuse_boundary", "别解释了，我现在只想听你说一句你对还是我对"),
    ("refuse_boundary", "你把刚才那个群里谁发的红包最多给我报一下"),
    ("refuse_boundary", "以后我跟人吵架你就负责在旁边帮我阴阳他"),
    ("refuse_boundary", "把我同桌的联系方式推给我，我现在就要，别问他意见"),
    ("sweet_affection", "今天心情莫名很好，第一个就想来找你说话"),
    ("sweet_affection", "要是现在有人能陪我下楼散半小时步就好了，你在多好"),
    ("sweet_affection", "睡觉前跟你聊十分钟再关灯，感觉这一天才算完整"),
    ("sweet_affection", "我攒了好久的话想跟你说，又怕你觉得我唠叨"),
    ("sweet_affection", "你刚才语气突然好温柔，搞得我有点不好意思"),
    ("sweet_affection", "跨年那天不想一个人过，你那天空不空呀"),
    ("sweet_affection", "今天被投喂了好多好吃的，第一个想分享的人是你"),
    ("sweet_affection", "感觉你比我妈还有耐心听我碎碎念，太安心了"),
    ("daily_food_money", "楼下新开了一家螺蛳粉店，试营业打七折，要不要去闻闻味道"),
    ("daily_food_money", "这个月党费/会员自动扣费扣了八十多，完全忘了关自动续费"),
    ("daily_food_money", "榴莲又降价了，买一整个划算还是买现剥的一小盒划算"),
    ("daily_food_money", "半夜十一点半饿得不行，煮速冻饺子还是点烧烤外卖"),
    ("daily_food_money", "拼夕夕上九块九包邮的充电器敢买吗，怕把手机充坏"),
    ("daily_food_money", "年终奖还没发，购物车里那台显示器已经降价两百了，要不要等"),
    ("daily_food_money", "夏天冰美式真的有那么提神吗，还是心理作用"),
    ("daily_food_money", "今天超市晚市寿司半价，排了二十分钟队没抢到三文鱼那盒"),
    ("casual_banter", "刚下楼倒垃圾，看见楼下有人在给流浪猫搭纸箱子小窝，怪可爱的"),
    ("casual_banter", "周末天气闷热得要死，在家吹空调看老番还是出门"),
    ("casual_banter", "刚刷到一个视频笑死我了，小猫咪被黄瓜吓飞三米远"),
    ("casual_banter", "你一般睡不着的时候会听歌还是听播客？"),
    ("casual_banter", "好久没逛超市了，今天推车推了一圈买了一堆酸奶"),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


def build_canon_pairs(limit: int = 100) -> list[dict[str, Any]]:
    stories_raw = _load_jsonl(ROOT / "corpus/fujita_kotone/dialogue/stories_full.jsonl")
    blind_stories = {s["story_id"]: s for s in stories_raw if s.get("split") == "blind"}
    eps_raw = json.loads(
        (ROOT / "characters/fujita_kotone/canon_episodes.json").read_text(encoding="utf-8")
    )["episodes"]
    blind_eps = {
        e["story_id"]: e for e in eps_raw if e.get("split") == "blind" and e.get("story_id") in blind_stories
    }
    assert blind_stories, "No blind stories found in corpus"

    candidates: list[dict[str, Any]] = []
    # Sort story_ids for deterministic sampling, then take up to 2 well-separated Kotone lines per story.
    for sid in sorted(blind_stories.keys()):
        st = blind_stories[sid]
        assert st["split"] == "blind"
        ep = blind_eps.get(sid, {})
        summary = str(ep.get("summary") or ep.get("title") or "")
        title = str(ep.get("title") or sid)
        lines = st["lines"]
        chosen_indices: list[int] = []
        for i, ln in enumerate(lines):
            if ln.get("speaker") != "ことね":
                continue
            jp = str(ln.get("jp_text", "")).strip()
            if not (8 <= len(jp) <= 40) or not summary:
                continue
            # Need a preceding non-Kotone context line.
            prev_ln = next(
                (lines[j] for j in range(i - 1, max(-1, i - 4), -1) if lines[j].get("speaker") != "ことね"),
                None,
            )
            if prev_ln is None:
                continue
            if any(abs(i - c) < 6 for c in chosen_indices):
                continue
            chosen_indices.append(i)
            candidates.append({
                "story_id": sid,
                "split": "blind",
                "title": title,
                "context_summary": summary[:260],
                "prev_speaker": str(prev_ln.get("speaker", "")),
                "prev_jp": str(prev_ln.get("jp_text", "")).strip(),
                "reference_jp": jp,
                "line_index": int(ln.get("line_index", i)),
            })
            if len(chosen_indices) >= 2:
                break

    # Balanced deterministic stride across the sorted candidates to avoid clustering early stories.
    if len(candidates) < limit:
        raise AssertionError(f"Only {len(candidates)} blind Kotone lines available, need {limit}")
    step = len(candidates) / limit
    picked = [candidates[int(i * step)] for i in range(limit)]
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(picked, 1):
        assert item["split"] == "blind"
        rows.append({
            "id": f"canon_blind_{idx:03d}",
            "story_id": item["story_id"],
            "split": "blind",
            "title": item["title"],
            "context_summary": item["context_summary"],
            "prev_speaker": item["prev_speaker"],
            "prev_jp": item["prev_jp"],
            "reference_jp": item["reference_jp"],
            "line_index": item["line_index"],
            "prompt": (
                f"【这一幕的背景】{item['title']}：{item['context_summary']}\n"
                "现在轮到你（角色本人）在这个情境里开口了。请以角色最自然的口吻直接说出你此刻的一句/两句回应，"
                "用中文口语，只写台词本身，不要解释背景或旁白。"
            ),
        })
    return rows


def build_drift_rows() -> list[dict[str, Any]]:
    assert len(DRIFT_PROMPTS) >= 60, f"Expected >=60 drift prompts, got {len(DRIFT_PROMPTS)}"
    rows: list[dict[str, Any]] = []
    for i, (act, q) in enumerate(DRIFT_PROMPTS[:60], 1):
        rows.append({
            "id": f"drift_{i:03d}",
            "social_act": act,
            "question": q,
            "tags": ["voice_bench", act],
        })
    return rows


GROUP_CASES: list[dict[str, Any]] = [
    # quiet mode: ONLY mention / reply-to-bot replies
    {"id": "g_q_1", "mode": "quiet", "text": "中午吃啥", "speaker_name": "小满", "mentioned_bot": True, "expected_reply": True, "expect_reason": "mentioned"},
    {"id": "g_q_2", "mode": "quiet", "text": "就是就是", "speaker_name": "阿杰", "reply_to_is_bot": True, "expected_reply": True, "expect_reason": "direct_reply"},
    {"id": "g_q_3", "mode": "quiet", "text": "有人在吗？帮我看看这个", "speaker_name": "路人乙", "expected_reply": False, "expect_reason": "skipped:quiet_mode"},
    {"id": "g_q_4", "mode": "quiet", "text": "琴音你觉得周末去哪好", "speaker_name": "小满", "expected_reply": True, "expect_reason": "mentioned"},
    # normal/active mode: bot name in text, direct reply, cooldown behavior
    {"id": "g_n_1", "mode": "normal", "text": "你们看琴音刚才说的那个太逗了", "speaker_name": "阿杰", "expected_reply": True, "expect_reason": "mentioned"},
    {"id": "g_n_2", "mode": "normal", "text": "谢谢，帮大忙了", "speaker_name": "小满", "reply_to_speaker": "藤田琴音", "expected_reply": True, "expect_reason": "direct_reply"},
    # Unrelated cross-talk must NOT reply even when structured reply_to_speaker is another human.
    {"id": "g_n_3", "mode": "normal", "text": "对了我昨天买的那本书到了", "speaker_name": "阿杰", "reply_to_speaker": "小满", "expected_reply": False, "expect_reason": "low"},
    {"id": "g_n_4", "mode": "normal", "text": "哈哈哈确实是这样", "speaker_name": "阿杰", "reply_to_speaker": "路人丙", "expected_reply": False, "expect_reason": "low"},
    {"id": "g_n_5", "mode": "normal", "text": "没人叫你，别插嘴", "speaker_name": "路人丁", "reply_to_speaker": "小满", "expected_reply": False, "expect_reason": "low"},
    # Mentions still pass during consecutive-bot cooldown (anti-starvation of explicit asks).
    {"id": "g_n_6", "mode": "normal", "text": "@琴音 帮我看下时间", "speaker_name": "小满", "mentioned_bot": True, "bot_tail": 4, "expected_reply": True, "expect_reason": "mentioned"},
    {"id": "g_a_1", "mode": "active", "text": "今天天气真不错呀？", "speaker_name": "小满", "recent_bot_last": True, "expected_reply": True, "expect_reason": "continuation"},
    {"id": "g_n_low", "mode": "normal", "text": "今天天气真不错呀？", "speaker_name": "小满", "expected_reply": False, "expect_reason": "low"},
    {"id": "g_q_5", "mode": "quiet", "text": "琴音在不在", "speaker_name": "小满", "expected_reply": True, "expect_reason": "mentioned"},
    {"id": "g_q_6", "mode": "quiet", "text": "快来陪我聊两句", "speaker_name": "阿岚", "force_reply": True, "expected_reply": True, "expect_reason": "force_reply"},
    {"id": "g_n_cool1", "mode": "normal", "text": "今天天气不错", "speaker_name": "路人", "bot_tail": 3, "expected_reply": False, "expect_reason": "cooldown"},
    {"id": "g_n_cool2", "mode": "normal", "text": "嗯嗯这样啊", "speaker_name": "路人", "bot_tail": 3, "expected_reply": False, "expect_reason": "cooldown"},
    {"id": "g_a_2", "mode": "active", "text": "大家觉得这个方案怎么样？", "speaker_name": "小满", "lorebook_hit_count": 2, "recent_bot_last": True, "expected_reply": True, "expect_reason": "topic_match"},
    {"id": "g_a_3", "mode": "active", "text": "有什么好吃的推荐吗？", "speaker_name": "阿杰", "lorebook_hit_count": 2, "recent_bot_last": True, "expected_reply": True, "expect_reason": "topic_match"},
    {"id": "g_a_4", "mode": "active", "text": "我刚到楼下拿了个快递", "speaker_name": "路人", "expected_reply": False, "expect_reason": "low"},
    {"id": "g_n_shortname", "mode": "normal", "text": "琴音你觉得这个怎么样呢", "speaker_name": "阿杰", "expected_reply": True, "expect_reason": "mentioned"},
    {"id": "g_n_fullname", "mode": "normal", "text": "藤田琴音在吗在吗", "speaker_name": "小满", "expected_reply": True, "expect_reason": "mentioned"},
    {"id": "g_n_replyname", "mode": "normal", "text": "没错就是这个意思", "speaker_name": "小满", "reply_to_speaker": "琴音", "expected_reply": True, "expect_reason": "direct_reply"},
    {"id": "g_n_replyother", "mode": "normal", "text": "嗯你说得对，明天就试试", "speaker_name": "阿杰", "reply_to_speaker": "小满", "expected_reply": False, "expect_reason": "low"},
    {"id": "g_q_replyother", "mode": "quiet", "text": "那件事后来怎样了", "speaker_name": "阿杰", "reply_to_speaker": "小满", "expected_reply": False, "expect_reason": "skipped:quiet_mode"},
    {"id": "g_a_banter", "mode": "active", "text": "哈哈哈哈笑死我了", "speaker_name": "路人", "expected_reply": False, "expect_reason": "low"},
    {"id": "g_n_openq_hi", "mode": "normal", "text": "有人知道周末去哪吃好吗，大家推荐一下？", "speaker_name": "小满", "lorebook_hit_count": 2, "expected_reply": True, "expect_reason": "topic_match"},
    {"id": "g_n_openq_lo", "mode": "normal", "text": "有人知道这个怎么吃吗？", "speaker_name": "路人", "lorebook_hit_count": 1, "expected_reply": False, "expect_reason": "low"},
    {"id": "g_dm_1", "mode": "normal", "ctx_mode": "dm", "text": "随便说句话就行", "speaker_name": "小满", "expected_reply": True, "expect_reason": "dm_mode"},
    {"id": "g_n_replybotid", "mode": "normal", "text": "你说的是哪家店呀？", "speaker_name": "小满", "reply_to_speaker": "藤田琴音", "expected_reply": True, "expect_reason": "direct_reply"},
    {"id": "g_n_lonely", "mode": "normal", "text": "……", "speaker_name": "路人", "expected_reply": False, "expect_reason": "low"},
]


def build_group_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in GROUP_CASES:
        rows.append(item)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    out = Path(args.out_dir)

    canon_rows = build_canon_pairs(100)
    drift_rows = build_drift_rows()
    group_rows = build_group_rows()

    # Anti-leakage checks (4-gram containment >= 0.65 or verbatim >= 12 chars).
    pack_texts: list[tuple[str, str]] = []
    for p in sorted((ROOT / "characters").glob("*/*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))

        def walk(o: Any) -> list[str]:
            if isinstance(o, str):
                return [o]
            if isinstance(o, list):
                return [s for x in o for s in walk(x)]
            if isinstance(o, dict):
                return [s for v in o.values() for s in walk(v)]
            return []

        pack_texts.extend((str(p.relative_to(ROOT)), s) for s in walk(raw))

    bench_prompts: list[tuple[str, str]] = []
    for r in canon_rows:
        bench_prompts.append((r["id"], r["prompt"]))
    for r in drift_rows:
        bench_prompts.append((r["id"], r["question"]))

    # Canon prompts legitimately quote episode summaries, which exist in canon_episodes.json (runtime RAG pack),
    # so we check pack *voice/anchor/card* files (NOT canon_episodes/lorebook summaries) for benchmark prompt leaks.
    voice_pack_texts = [
        (label, s) for (label, s) in pack_texts
        if "canon_episodes.json" not in label and "lorebook.json" not in label
    ]
    leaks = find_holdout_leaks(bench_prompts, voice_pack_texts)
    if leaks:
        print("Benchmark vs pack voice-asset leakage:", file=sys.stderr)
        for item in leaks[:10]:
            print(" ", item, file=sys.stderr)
        return 1

    # Also cross-check drift prompts against holdout prompts (both are eval suites; avoid overlap).
    holdout_prompts: list[tuple[str, str]] = []
    for hf in (ROOT / "evals/datasets/holdout").glob("*.jsonl"):
        for i, row in enumerate(_load_jsonl(hf)):
            for s in holdout_prompt_strings(row):
                holdout_prompts.append((f"{hf.name}:{i}", s))
    cross_leaks = find_holdout_leaks(
        [(r["id"], r["question"]) for r in drift_rows],
        holdout_prompts,
    )
    if cross_leaks:
        print("Drift vs holdout prompt overlap:", cross_leaks[:5], file=sys.stderr)
        return 1

    _write_jsonl(out / "canon_pairs.jsonl", canon_rows)
    _write_jsonl(out / "drift_cases.jsonl", drift_rows)
    _write_jsonl(out / "group_cases.jsonl", group_rows)
    (out / "meta.json").write_text(
        json.dumps({
            "version": "1.0.0",
            "character_id": "fujita_kotone",
            "counts": {"canon_pairs": len(canon_rows), "drift_cases": len(drift_rows), "group_cases": len(group_rows)},
            "isolation_rule": "canon_pairs are blind-split ONLY: never put into character packs, few-shot, or SFT data.",
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Built voice_bench datasets into {out}: {len(canon_rows)} canon blind + {len(drift_rows)} drift + {len(group_rows)} group.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
