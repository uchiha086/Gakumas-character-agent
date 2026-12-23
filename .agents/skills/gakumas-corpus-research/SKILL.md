---
name: gakumas-corpus-research
description: >-
  Use this skill exclusively when researching official canon, extracting full game
  story scripts or dialogue, building corpus/<id>/, or distilling character packs
  and leak-free eval datasets for Gakuen Idolmaster (学園アイドルマスター / Gakumas)
  characters in this repository.
---

# Gakumas Corpus Research & Ingestion Skill

> Scope: **Strictly Gakuen Idolmaster (`学園アイドルマスター`) characters only.**
> Full reference playbook: [docs/GAKUMAS_CORPUS_PLAYBOOK.md](../../../docs/GAKUMAS_CORPUS_PLAYBOOK.md)
> Schema contract: [schemas/corpus_record.schema.json](../../../schemas/corpus_record.schema.json)

## Core Non-Negotiable Red Lines

1. **100% Canon Only**: Zero fanfiction, zero headcanon, zero fabricated plot lines/quotes. Every record must trace back to `corpus/<id>/sources.json`.
2. **Japanese Original Only**: Extract only the CSV `text` column (strip `<r\=...>...</r>` ruby tags, keep `\n`). Never treat `trans` as canon source text.
3. **60/20/20 Story-Level Isolation**: `scripts/import_corpus.py` assigns deterministic SHA-256 `train`/`dev`/`blind` splits by `story_id`. Never leak `blind` `story_id`s into `derived/` or `characters/<id>/` before post-Phase 5 closure (`validate_assets.py` enforces this).
4. **Third-Party Mention Isolation**: Stories where the character is only mentioned (`mentions_by_others.jsonl`) go to `behavior/third_party_profile.jsonl` with `is_character_known: false` and `usage: "persona_profiling_only"`.

## Quick Source Registry

- **Game Story Repos** (clone shallowly into gitignored `data/raw_sources/`):
  - `https://github.com/DreamGallery/Campus-Story` (`CSV/`: `cidol/csprt/dear/event/live/other/pevent/pgrowth/pstory/unit`; README links `vertesan/gakumasu-diff` card YAML IDs & Bilibili `space.bilibili.com/2546078`)
  - `https://github.com/imas-tools/gakuen-adapted-stories` (`data/adv/`: adds `gasha/pstep/pweek/presult/produce/startup/tutorial`)
- **Asset Manifest Tool Caveat**:
  - `https://github.com/AllenHeartcore/GkmasObjectManager` exports asset manifests only (`objectName,md5,name,size,state`). `home_cmmn` / `sud_vo_system_<code>` reference `.awb` audio bundles, NOT subtitle tables. Never probe live game APIs or bypass auth; source home/system lines from `startup/tutorial/gasha/pweek/live` CSVs + SeesaaWiki notification voice tables.
- **Official Web Sources (Tier 1)**:
  - Character bio: `https://gakuen.idolmaster-official.jp/idol/<english_name>`（14 位育成偶像 + `/idol/kunio/` 学园长 + `/idol/asari/` 亜紗里老师 + `/chara/` 团体页；学校页 `/introduction/` `/system/` `/media/` `/road-to-a-plus/` `/asari/`）
  - Official 4-koma: `https://gakuen.idolmaster-official.jp/media/comics`
  - Official manga (`GOLD RUSH`): `https://idolmaster-official.jp/` (cross-checked via `dengekionline.com`, `k-manga.jp`, `cmoa.jp`)
  - Music/lyrics/credits: `https://www.uta-net.com/`, `https://game8.jp/`, `https://hitkyoku.com/`
  - Official PV / 4K HDR MV: YouTube `アイドルマスターチャンネル`
- **Cross-Check Wikis (Tier 2 — never promote fan theory to canon)**:
  - `https://seesaawiki.jp/gakumas/`, `https://zh.moegirl.org.cn/`, `https://atwiki.jp/`, `https://wikiwiki.jp/`

## 14 Playable Character Codes (incl. 2.5th anniv `hkne`)

`amao` 有村麻央 | `atbm` 雨夜燕 | `fktn` 藤田ことね | `hmsz` 秦谷美鈴 | `hrnm` 姫崎莉波 | `hski` 花海咲季 | `hume` 花海佑芽 | `jsna` 十王星南 | `kcna` 倉本千奈 | `kllj` 葛城リーリヤ | `shro` 篠澤広 | `ssmk` 紫雲清夏 | `ttmr` 月村手毬 | `hkne` 氷渡香名江

## 6-Step Execution Checklist

1. **Clone story repos** (if missing):
   ```powershell
   New-Item -ItemType Directory -Force -Path data/raw_sources | Out-Null
   git clone --depth 1 https://github.com/DreamGallery/Campus-Story.git data/raw_sources/Campus-Story
   git clone --depth 1 https://github.com/imas-tools/gakuen-adapted-stories.git data/raw_sources/gakuen-adapted-stories
   ```
2. **Gather official metadata**: Populate `corpus/<id>/sources.json`, `canon/identity.jsonl`, and `canon/world_facts.jsonl`.
3. **Ingest & mine canon scripts**:
   ```powershell
   python scripts/import_corpus.py --character-id <id> --character-code <code> --speaker-aliases "<exact_jp_aliases>" --mention-keywords "<keywords>" --output-dir corpus/<id>
   ```
4. **Distill episodes & third-party profiles** (requires `DEEPSEEK_API_KEY` in `.env`; keep `--splits train` until post-closure):
   ```powershell
   python scripts/distill_canon_episodes.py --character-id <id> --corpus-dir corpus/<id> --mode all --splits train --concurrency 8
   ```
5. **Build derived pools & isolated evals**, then calibrate `characters/<id>/{character_card,lorebook,initial_state}.json` from empirical frequencies:
   ```powershell
   python scripts/build_derived_and_evals.py --character-id <id> --corpus-dir corpus/<id>
   ```
6. **Verify guardrails**:
   ```powershell
   python scripts/gate.py
   ```
   *(Only after full project closure, merge all splits into runtime canon RAG:)*
   ```powershell
   python scripts/distill_canon_episodes.py --character-id <id> --corpus-dir corpus/<id> --mode episodes --splits train,dev,blind --concurrency 8
   ```

## Shared World Pack & Epistemic Boundary (v3.1)

- Cross-character world rules, entity bios and 1-hop relations live in `shared_canon/world_canon.json` (`WorldCanonPack`); each character's familiarity / personally-experienced story IDs live in `characters/<id>/knowledge_view.json`.
- Rebuild offline/online via `python scripts/fetch_official_pages.py` and `python scripts/build_shared_canon.py` (`--offline` reuses cache). Mine `pstory` `world-explanation*.csv`, all 66 `unit` main episodes, `tutorial`/`produce` diegetic lessons, and Gokugetsu/N.I.A scripts — not only stories where the target character speaks.
- Never merge `十王社長` (十王龍正, 100Pro CEO) with 学园长 `十王邦夫`. Never use 1-char aliases/triggers (`初`). Keep `manga_gold_rush` / `four_koma` continuity out of `game_main` experience unless explicitly queried and labelled.

## Top Pitfalls to Avoid

- **Never substring-match speakers** (`ことねの妹`, `ことねファン`, `脳内のことね` are not the character); split on `・＆&、,/／` and match exact aliases.
- **Skip empty placeholder CSVs** (`gasha/continuous/<code>-01..06.csv` with only `info`/`译者` rows).
- **Keep `initial_state.json` `activity` neutral** (avoid anchoring props like `"翻看兼职排班表"` that trigger multi-turn repetition).
- **Calibrate catchphrases & pronouns empirically** instead of stereotyping.
- **Do not hallucinate unindexed canon plots**; instruct the dialogue prompt to say it does not remember clearly when unretrieved.
