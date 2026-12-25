"""Layer 2 pure-engine shared world canon retriever (entity + lexical + 1-hop graph).

Read-only and deterministic: no I/O SDK imports, no hardcoded character IDs, and no session DB access.
Enforces continuity, character familiarity / profile-stat privacy, and event experience boundaries
BEFORE anything is injected into the prompt.
"""

from __future__ import annotations

import re
import unicodedata

from backend.engine.shared.config import WorldCanonRagConfig
from backend.engine.shared.models import (
    CharacterKnowledgeView,
    CharacterState,
    EntityKnowledgeView,
    EntityRelation,
    WorldCanonEvent,
    WorldCanonPack,
    WorldCanonSelection,
    WorldEntity,
    WorldFact,
    WorldFactTrace,
)
from backend.engine.shared.text_utils import (
    detect_allowed_continuities,
    find_nonself_possessive_owners,
    normalize_cjk_glyphs,
)

_WS_RE = re.compile(r"\s+")
_ASCII_BOUNDARY_FMT = r"(?<![a-z0-9]){}(?![a-z0-9])"

_PREDICATE_HINTS: dict[str, tuple[str, ...]] = {
    "height": ("身高", "身長", "多高", "个子"),
    "weight": ("体重", "多重"),
    "three_size": ("三围", "スリーサイズ"),
    "blood_type": ("血型",),
    "birthday": ("生日", "誕生日", "几月生", "哪天生日"),
    "zodiac": ("星座",),
    "age": ("年龄", "几岁", "多大年纪", "年齢"),
    "birthplace": ("出身", "哪里人", "哪儿人", "来自哪里", "来自哪"),
    "hobby": ("兴趣", "爱好", "趣味"),
    "specialty": ("特长", "特技", "擅长"),
    "dominant_hand": ("惯用手", "利き手", "左撇子", "右撇子"),
    "cv": ("声优", "配音", "CV"),
}

_RULE_TOPIC_RE = re.compile(r"规则|赛制|怎么比|流程|制度|条件|资格|选拔|考试|试验|区别|不同")
_DEF_TOPIC_RE = re.compile(r"是什么|什么是|什么意思|是啥|介绍|讲讲|科普")
_REL_TOPIC_RE = re.compile(
    r"什么关系|关系|亲属|父子|父女|祖孙|爷孙|爸爸|父亲|妈妈|祖父|爷爷|儿子|女儿|姐妹|兄弟|搭档|队友"
)
_SELF_INTRO_RE = re.compile(r"自我介绍|介绍一下你|你的资料|你的档案|个人资料")
_WH_HINT = re.compile(r"谁|什么|哪|几|多少|吗|怎么|为什么|认识|熟|关系")
_GENERIC_KW = frozenset(
    {"是什么", "什么是", "什么意思", "是啥", "是谁", "为什么", "怎么样", "如何", "多少", "哪些"}
)

_ROLE_NAME_SUFFIXES = ("前辈", "学园长", "社长", "会长", "理事长", "老师", "经理")

_RULE_PREDICATES = frozenset(
    {"rule", "definition", "format", "curriculum", "mechanics", "term", "exam_rule"}
)
_REL_PREDICATES = frozenset(
    {"family", "relation", "member", "membership", "role", "affiliation", "leader", "unit_member"}
)

_FAM_LABELS: dict[str, str] = {
    "self": "角色本人",
    "close": "角色亲近/熟悉的人",
    "familiar": "角色熟悉的人",
    "public_only": "角色仅公开层面了解",
    "heard_only": "角色仅听说·未深交",
    "unfamiliar": "非现实私交·勿编造深交",
}
_CONT_LABELS: dict[str, str] = {
    "game_main": "游戏本篇",
    "manga_gold_rush": "漫画GOLD RUSH线·非游戏本篇",
    "four_koma": "官方四格线",
    "collab": "联动企划",
    "spinoff": "外传/衍生线",
}
_LAYER_LABELS: dict[str, str] = {
    "world_rule": "世界/制度设定",
    "entity_bio": "设定/履历",
    "profile_stat": "官方档案数值·勿无故背诵",
    "private_event": "私下经历",
}


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", normalize_cjk_glyphs(text)).casefold()


def _compact(text: str) -> str:
    return _WS_RE.sub("", _norm(text))


def _has_cjk(text: str) -> bool:
    return any(
        (0x4E00 <= ord(ch) <= 0x9FFF)
        or (0x3040 <= ord(ch) <= 0x30FF)
        or (0x3400 <= ord(ch) <= 0x4DBF)
        for ch in text
    )


def _alias_matches(alias: str, query_norm: str, query_compact: str) -> bool:
    a_comp = _compact(alias)
    if not a_comp:
        return False
    if len(a_comp) < 2:
        if not (a_comp.isascii() and a_comp.isalnum()):
            return query_compact == a_comp
        # Single-letter ASCII code (e.g. "P" for Producer): token boundary, not inside Python/API.
        pattern = _ASCII_BOUNDARY_FMT.format(re.escape(_norm(alias).strip()))
        return re.search(pattern, query_norm, flags=re.IGNORECASE) is not None
    if _has_cjk(alias):
        return a_comp in query_compact
    # ASCII / numeric / dotted codes (e.g. N.I.A, HIF, SSR, hkne): word-ish boundaries.
    pattern = _ASCII_BOUNDARY_FMT.format(re.escape(_norm(alias).strip()))
    return re.search(pattern, query_norm, flags=re.IGNORECASE) is not None


def _char_bigram_overlap(query_compact: str, target_text: str) -> float:
    t_comp = _compact(target_text)
    if len(query_compact) < 4 or len(t_comp) < 4:
        return 0.0
    q_grams = {query_compact[i : i + 2] for i in range(len(query_compact) - 1)}
    t_grams = {t_comp[i : i + 2] for i in range(len(t_comp) - 1)}
    if not q_grams or not t_grams:
        return 0.0
    return len(q_grams & t_grams) / len(q_grams)


class WorldCanonRetriever:
    def __init__(self, config: WorldCanonRagConfig) -> None:
        self._config = config
        self._wh_re = re.compile(config.wh_question_pattern, re.IGNORECASE)
        self._pred_res: dict[str, re.Pattern[str]] = {
            pred: re.compile("|".join(re.escape(t) for t in terms), re.IGNORECASE)
            for pred, terms in _PREDICATE_HINTS.items()
        }

    def update_config(self, config: WorldCanonRagConfig) -> None:
        self._config = config
        self._wh_re = re.compile(config.wh_question_pattern, re.IGNORECASE)
        self._pred_res = {
            pred: re.compile("|".join(re.escape(t) for t in terms), re.IGNORECASE)
            for pred, terms in _PREDICATE_HINTS.items()
        }

    def _allowed_continuities(self, query: str, state: CharacterState) -> set[str]:
        if not self._config.respect_continuity:
            return {"game_main", "manga_gold_rush", "four_koma", "collab", "spinoff"}
        return set(detect_allowed_continuities(query, state.custom_flags))

    def retrieve(
        self,
        *,
        pack: WorldCanonPack,
        view: CharacterKnowledgeView | None,
        state: CharacterState,
        query: str,
        character_id: str,
        vector_scores: dict[str, float] | None = None,
        identity_only: bool = False,
    ) -> WorldCanonSelection:
        if not self._config.enabled or not pack.entities or not query.strip():
            return WorldCanonSelection()

        entities_by_id = {e.id: e for e in pack.entities}
        view_map: dict[str, EntityKnowledgeView] = (
            {ev.entity_id: ev for ev in view.entity_views} if view is not None else {}
        )
        self_id = self._resolve_self_entity_id(pack, entities_by_id, view, character_id)
        query_norm = _norm(query)
        q_comp = _compact(query)
        mentioned, derived_surnames = self._collect_mentioned_entities(
            pack=pack, entities_by_id=entities_by_id, query_norm=query_norm, q_comp=q_comp
        )
        if identity_only:
            return self._select_identity_only(pack=pack, entities_by_id=entities_by_id, mentioned=mentioned)

        mentioned_ids = set(mentioned)
        other_mentioned_ids = mentioned_ids - ({self_id} if self_id else set())
        mention_spans = self._collect_mention_spans(
            pack=pack, mentioned_ids=mentioned_ids, derived_surnames=derived_surnames, q_comp=q_comp
        )
        self_ent = entities_by_id.get(self_id) if self_id else None
        self_terms: list[str] = ["你", "你自己"]
        if self_ent is not None:
            self_terms.extend([self_ent.name_ja, self_ent.name_zh, *self_ent.aliases])
        nonself_owners = find_nonself_possessive_owners(query, self_terms)

        strong_person_subjects = {
            eid for eid in mentioned_ids
            if entities_by_id[eid].entity_type == "person" and mentioned[eid] >= 3
        }
        allowed_cont = self._allowed_continuities(query, state)
        explicit_person_cont_ok = strong_person_subjects

        wh_query = bool(self._wh_re.search(query)) or bool(_WH_HINT.search(query))
        rule_topic = bool(_RULE_TOPIC_RE.search(query))
        def_topic = bool(_DEF_TOPIC_RE.search(query))
        rel_topic = bool(_REL_TOPIC_RE.search(query))
        self_intro = bool(_SELF_INTRO_RE.search(query))
        pred_hits = {p for p, rgx in self._pred_res.items() if rgx.search(query)}

        scored_facts, picked_facts, fact_labels = self._score_and_select_facts(
            pack=pack,
            entities_by_id=entities_by_id,
            view_map=view_map,
            self_id=self_id,
            query=query,
            q_comp=q_comp,
            mentioned=mentioned,
            mentioned_ids=mentioned_ids,
            other_mentioned_ids=other_mentioned_ids,
            mention_spans=mention_spans,
            nonself_owners=nonself_owners,
            allowed_cont=allowed_cont,
            explicit_person_cont_ok=explicit_person_cont_ok,
            wh_query=wh_query,
            rule_topic=rule_topic,
            def_topic=def_topic,
            self_intro=self_intro,
            pred_hits=pred_hits,
            vector_scores=vector_scores,
        )
        picked_rels = self._select_relations(
            pack=pack,
            self_id=self_id,
            mentioned_ids=mentioned_ids,
            allowed_cont=allowed_cont,
            explicit_person_cont_ok=explicit_person_cont_ok,
            rel_topic=rel_topic,
        )
        picked_events, event_labels = self._select_events(
            pack=pack,
            entities_by_id=entities_by_id,
            view=view,
            query=query,
            q_comp=q_comp,
            mentioned_ids=mentioned_ids,
            allowed_cont=allowed_cont,
        )
        ctx_entities, entity_labels = self._build_context_entities(
            pack=pack,
            entities_by_id=entities_by_id,
            view_map=view_map,
            self_id=self_id,
            mentioned=mentioned,
            mentioned_ids=mentioned_ids,
            picked_facts=picked_facts,
            picked_rels=picked_rels,
            wh_query=wh_query,
        )
        self._apply_char_budget(
            picked_facts=picked_facts,
            fact_labels=fact_labels,
            picked_rels=picked_rels,
            picked_events=picked_events,
            event_labels=event_labels,
            ctx_entities=ctx_entities,
            entity_labels=entity_labels,
        )
        traces = self._build_fact_traces(
            scored_facts=scored_facts, picked_facts=picked_facts, entities_by_id=entities_by_id
        )
        return WorldCanonSelection(
            facts=picked_facts,
            relations=picked_rels,
            events=picked_events,
            context_entities=ctx_entities,
            fact_labels=fact_labels,
            event_labels=event_labels,
            entity_labels=entity_labels,
            traces=traces,
        )

    @staticmethod
    def _resolve_self_entity_id(
        pack: WorldCanonPack,
        entities_by_id: dict[str, WorldEntity],
        view: CharacterKnowledgeView | None,
        character_id: str,
    ) -> str:
        if view is not None and view.self_entity_id in entities_by_id:
            return view.self_entity_id
        if character_id:
            return next((e.id for e in pack.entities if e.character_id == character_id), "")
        return ""

    @staticmethod
    def _familiarity_for(subj_id: str, self_id: str, view_map: dict[str, EntityKnowledgeView]) -> str:
        if subj_id == self_id:
            return "self"
        ev = view_map.get(subj_id)
        return ev.familiarity if ev is not None else "public_only"

    def _collect_mentioned_entities(
        self,
        *,
        pack: WorldCanonPack,
        entities_by_id: dict[str, WorldEntity],
        query_norm: str,
        q_comp: str,
    ) -> tuple[dict[str, int], dict[str, str]]:
        mentioned: dict[str, int] = {}
        for ent in pack.entities:
            best_len = 0
            for term in (ent.name_ja, ent.name_zh, *ent.aliases):
                if _alias_matches(term, query_norm, q_comp):
                    best_len = max(best_len, len(_compact(term)))
            if best_len > 0:
                mentioned[ent.id] = best_len

        for abbr, target_eid in self._config.abbr_entity_map.items():
            a_norm = _norm(abbr).strip()
            if not a_norm or target_eid not in entities_by_id:
                continue
            pat = _ASCII_BOUNDARY_FMT.format(re.escape(a_norm))
            if re.search(pat, query_norm, flags=re.IGNORECASE):
                mentioned[target_eid] = max(mentioned.get(target_eid, 0), max(1, len(a_norm)))

        surname_counts: dict[str, int] = {}
        for ent in pack.entities:
            if ent.entity_type != "person":
                continue
            zh_c = _compact(ent.name_zh)
            if 3 <= len(zh_c) <= 4 and _has_cjk(zh_c) and not zh_c.endswith(_ROLE_NAME_SUFFIXES):
                surname_counts[zh_c[:2]] = surname_counts.get(zh_c[:2], 0) + 1
        derived_surnames: dict[str, str] = {}
        for ent in pack.entities:
            if ent.entity_type != "person":
                continue
            zh_c = _compact(ent.name_zh)
            if 3 <= len(zh_c) <= 4 and _has_cjk(zh_c) and not zh_c.endswith(_ROLE_NAME_SUFFIXES):
                sur = zh_c[:2]
                if surname_counts.get(sur) == 1 and sur in q_comp:
                    derived_surnames[sur] = ent.id
                    mentioned[ent.id] = max(mentioned.get(ent.id, 0), len(sur))
        return mentioned, derived_surnames

    def _select_identity_only(
        self,
        *,
        pack: WorldCanonPack,
        entities_by_id: dict[str, WorldEntity],
        mentioned: dict[str, int],
    ) -> WorldCanonSelection:
        identity = WorldCanonSelection()
        for eid in sorted(mentioned, key=lambda key: (-mentioned[key], key)):
            ent = entities_by_id[eid]
            if ent.entity_type != "person" or eid not in pack.work_members or not pack.work_aliases:
                continue
            if len(identity.context_entities) >= self._config.max_context_entities:
                break
            identity.context_entities.append(ent)
            identity.entity_labels[eid] = f"原作《{pack.work_aliases[0]}》，不构成图片身份证明"
        return identity

    @staticmethod
    def _collect_mention_spans(
        *,
        pack: WorldCanonPack,
        mentioned_ids: set[str],
        derived_surnames: dict[str, str],
        q_comp: str,
    ) -> dict[str, list[tuple[int, int]]]:
        mention_spans: dict[str, list[tuple[int, int]]] = {}
        for ent in pack.entities:
            if ent.id not in mentioned_ids:
                continue
            spans: list[tuple[int, int]] = []
            terms: list[str] = [ent.name_ja, ent.name_zh, *ent.aliases]
            terms.extend(s for s, eid in derived_surnames.items() if eid == ent.id)
            for term in terms:
                t_comp = _compact(term)
                if len(t_comp) < 2 or (not _has_cjk(term)):
                    continue
                start = q_comp.find(t_comp)
                while start != -1:
                    spans.append((start, start + len(t_comp)))
                    start = q_comp.find(t_comp, start + 1)
            mention_spans[ent.id] = spans
        return mention_spans

    def _score_and_select_facts(
        self,
        *,
        pack: WorldCanonPack,
        entities_by_id: dict[str, WorldEntity],
        view_map: dict[str, EntityKnowledgeView],
        self_id: str,
        query: str,
        q_comp: str,
        mentioned: dict[str, int],
        mentioned_ids: set[str],
        other_mentioned_ids: set[str],
        mention_spans: dict[str, list[tuple[int, int]]],
        nonself_owners: list[str] | set[str],
        allowed_cont: set[str],
        explicit_person_cont_ok: set[str],
        wh_query: bool,
        rule_topic: bool,
        def_topic: bool,
        self_intro: bool,
        pred_hits: set[str],
        vector_scores: dict[str, float] | None,
    ) -> tuple[
        list[tuple[float, int, WorldFact, str, bool, bool]],
        list[WorldFact],
        dict[str, str],
    ]:
        def attr_belongs_to_subj(subj_id: str, pred: str) -> bool:
            if not other_mentioned_ids:
                return True
            owner_ends: list[tuple[int, str]] = []
            for eid, spans in mention_spans.items():
                for _s, end in spans:
                    owner_ends.append((end, eid))
            for m in self._pred_res[pred].finditer(q_comp):
                p = m.start()
                prior = [(end, eid) for end, eid in owner_ends if 0 <= p - end <= 20]
                if prior:
                    nearest_eid = max(prior, key=lambda pair: (pair[0], pair[1] == subj_id))[1]
                    if nearest_eid == subj_id:
                        return True
            return False

        def continuity_ok(cont: str, subj_id: str) -> bool:
            if cont in allowed_cont:
                return True
            return subj_id in explicit_person_cont_ok

        scored_facts: list[tuple[float, int, WorldFact, str, bool, bool]] = []
        for fact in pack.facts:
            if not fact.enabled or fact.subject_entity_id not in entities_by_id:
                continue
            subj_id = fact.subject_entity_id
            if not continuity_ok(fact.continuity, subj_id):
                continue
            subj_ent = entities_by_id[subj_id]
            subj_terms = {
                _compact(a)
                for a in (subj_ent.name_ja, subj_ent.name_zh, *subj_ent.aliases)
                if len(_compact(a)) >= 2
            }
            kw_hits = [
                kw for kw in fact.keywords
                if len(_compact(kw)) >= 2
                and kw not in _GENERIC_KW
                and _compact(kw) not in subj_terms
                and _compact(kw) in q_comp
            ]
            pred_hit = fact.predicate in pred_hits
            fam = self._familiarity_for(subj_id, self_id, view_map)
            is_self_subj = subj_id == self_id

            allow_profile_stat = (
                True if is_self_subj else (
                    view_map[subj_id].allow_profile_stat
                    if subj_id in view_map
                    else fam in ("close", "familiar")
                )
            ) and fam not in ("unfamiliar",)
            if fact.fact_layer == "profile_stat" and not allow_profile_stat:
                continue
            if fact.fact_layer == "private_event" and not is_self_subj and fam in (
                "unfamiliar", "heard_only", "public_only"
            ):
                continue

            subj_match = subj_id in mentioned_ids
            self_bio_default = (
                is_self_subj
                and not other_mentioned_ids
                and not nonself_owners
                and (pred_hit or self_intro)
            )
            topic_pred_match = (
                (rule_topic and fact.predicate in _RULE_PREDICATES)
                or (def_topic and fact.predicate in {"definition", "term", "overview"})
            )
            specific_match = bool(pred_hit or kw_hits or topic_pred_match or self_intro)

            if fact.fact_layer == "profile_stat" and is_self_subj and nonself_owners and not self_intro:
                continue
            if fact.fact_layer == "profile_stat" and not (
                (pred_hit and attr_belongs_to_subj(subj_id, fact.predicate))
                or (is_self_subj and self_intro)
                or (kw_hits and not other_mentioned_ids)
            ):
                continue

            lexical_admit = not (
                not subj_match and not self_bio_default and (
                    len(kw_hits) < 2 and not (topic_pred_match and kw_hits)
                )
            )
            vec_cos = vector_scores.get(fact.id, 0.0) if vector_scores else 0.0
            is_q_like = wh_query or "吗" in query or "呢" in query or query.rstrip().endswith(("?", "？"))
            vec_subject_ok = not other_mentioned_ids or subj_match or fact.fact_layer == "world_rule"
            vec_admit = bool(
                vector_scores is not None
                and self._config.vector_supplement_enabled
                and vec_cos >= self._config.vector_min_cosine
                and is_q_like
                and vec_subject_ok
            )
            vec_only = bool(vec_admit and not lexical_admit)
            if not lexical_admit and not vec_admit:
                continue

            if vec_only:
                base = 45.0
            elif subj_match:
                base = 55.0 + min(20.0, mentioned[subj_id] * 1.5)
            elif self_bio_default:
                base = 50.0
            else:
                base = 25.0

            if base <= 0.0 and not specific_match:
                continue

            score = base
            if pred_hit:
                score += 32.0
            score += min(36.0, len(kw_hits) * 14.0)
            if topic_pred_match:
                score += 14.0
            if self_intro and is_self_subj:
                score += 25.0
            if not specific_match and subj_match:
                if fact.predicate not in ("official_summary", "definition", "school_role"):
                    score -= 25.0
            score += min(0.9, _char_bigram_overlap(q_comp, fact.fact_text + " " + " ".join(fact.keywords)) * 5)

            cont_label = _CONT_LABELS.get(fact.continuity, fact.continuity)
            layer_label = _LAYER_LABELS.get(fact.fact_layer, fact.fact_layer)
            fam_label = _FAM_LABELS.get(fam, fam)
            label_parts = [cont_label, layer_label]
            if not is_self_subj and fact.fact_layer != "world_rule":
                label_parts.append(fam_label)
            elif fact.fact_layer == "profile_stat":
                label_parts.append("本人官方档案")
            if fact.time_scope and fact.time_scope != "通用" and fact.continuity == "game_main":
                label_parts.append(fact.time_scope)
            label = "｜".join(label_parts)
            if vec_only:
                score = base + min(18.0, max(0.0, (vec_cos - self._config.vector_min_cosine) * 200.0))
                specific_match = True
            scored_facts.append((score, fact.priority, fact, label, specific_match, vec_only))

        scored_facts.sort(key=lambda item: (-item[0], -item[1], item[2].id))
        picked_facts: list[WorldFact] = []
        fact_labels: dict[str, str] = {}
        generic_per_subject: dict[str, int] = {}
        per_pred_count: dict[tuple[str, str], int] = {}
        vec_only_picked = 0
        for _score, _prio, fact, label, specific_match, is_vec_only in scored_facts:
            if len(picked_facts) >= self._config.max_facts:
                break
            if is_vec_only:
                if vec_only_picked >= self._config.vector_max_extra_facts:
                    continue
                vec_only_picked += 1
            pred_key = (fact.subject_entity_id, fact.predicate)
            p_cnt = per_pred_count.get(pred_key, 0)
            if p_cnt >= (2 if specific_match else 1):
                continue
            if not specific_match:
                cnt = generic_per_subject.get(fact.subject_entity_id, 0)
                if cnt >= 2:
                    continue
                generic_per_subject[fact.subject_entity_id] = cnt + 1
            per_pred_count[pred_key] = p_cnt + 1
            picked_facts.append(fact)
            fact_labels[fact.id] = label
        return scored_facts, picked_facts, fact_labels

    def _select_relations(
        self,
        *,
        pack: WorldCanonPack,
        self_id: str,
        mentioned_ids: set[str],
        allowed_cont: set[str],
        explicit_person_cont_ok: set[str],
        rel_topic: bool,
    ) -> list[EntityRelation]:
        rel_candidates: list[tuple[float, int, EntityRelation]] = []
        for rel in pack.relations:
            if not rel.enabled:
                continue
            if rel.continuity not in allowed_cont and not (
                rel.subject_entity_id in explicit_person_cont_ok
                and rel.object_entity_id in explicit_person_cont_ok
            ):
                continue
            s_in = rel.subject_entity_id in mentioned_ids
            o_in = rel.object_entity_id in mentioned_ids
            if not (s_in or o_in):
                continue
            if s_in and o_in:
                score = 100.0 + rel.priority * 0.1
            elif rel_topic:
                score = 65.0 + rel.priority * 0.05
            else:
                score = 30.0 + rel.priority * 0.05
                if self_id and (rel.subject_entity_id == self_id or rel.object_entity_id == self_id):
                    score += 20.0
            rel_candidates.append((score, rel.priority, rel))
        rel_candidates.sort(key=lambda item: (-item[0], -item[1], item[2].id))
        return [item[2] for item in rel_candidates[: self._config.max_relations]]

    def _select_events(
        self,
        *,
        pack: WorldCanonPack,
        entities_by_id: dict[str, WorldEntity],
        view: CharacterKnowledgeView | None,
        query: str,
        q_comp: str,
        mentioned_ids: set[str],
        allowed_cont: set[str],
    ) -> tuple[list[WorldCanonEvent], dict[str, str]]:
        exp_ids = set(view.experienced_story_ids) if view is not None else set()
        pub_ids = set(view.public_known_story_ids) if view is not None else set()
        meta_plot_q = bool(re.search(r"第.{1,4}话|第.{1,4}章|原作剧情|哪一集|哪集|剧情里|原作里", query))
        ev_candidates: list[tuple[float, int, WorldCanonEvent, str]] = []
        mentioned_aliases_comp = {
            _compact(t)
            for eid in mentioned_ids
            for t in (
                entities_by_id[eid].name_ja,
                entities_by_id[eid].name_zh,
                *entities_by_id[eid].aliases,
            )
        }
        for ev in pack.events:
            if not ev.enabled or ev.continuity not in allowed_cont:
                continue
            p_match = len(set(ev.participant_entity_ids) & mentioned_ids)
            kw_hit = sum(
                1
                for k in ev.keywords
                if len(_compact(k)) >= 2
                and k not in _GENERIC_KW
                and _compact(k) not in mentioned_aliases_comp
                and _compact(k) in q_comp
            )
            if p_match == 0 and kw_hit == 0:
                continue
            if ev.story_id in exp_ids or (view is None and p_match > 0):
                ev_label = f"{_CONT_LABELS.get(ev.continuity, ev.continuity)}｜角色亲历"
            elif ev.publicly_announced or ev.story_id in pub_ids:
                ev_label = f"{_CONT_LABELS.get(ev.continuity, ev.continuity)}｜公开演出/公开信息（非私下细节）"
            elif meta_plot_q:
                ev_label = "原作剧情客观梗概｜非角色亲历记忆，勿当作自己经历讲述"
            else:
                continue
            score = (
                p_match * 35.0
                + kw_hit * 16.0
                + (18.0 if p_match >= 2 else 0.0)
                + ev.priority * 0.1
            )
            ev_candidates.append((score, ev.priority, ev, ev_label))
        ev_candidates.sort(key=lambda item: (-item[0], -item[1], item[2].id))
        picked_events: list[WorldCanonEvent] = []
        event_labels: dict[str, str] = {}
        for _s, _p, ev, lbl in ev_candidates[: self._config.max_events]:
            picked_events.append(ev)
            event_labels[ev.id] = lbl
        return picked_events, event_labels

    def _build_context_entities(
        self,
        *,
        pack: WorldCanonPack,
        entities_by_id: dict[str, WorldEntity],
        view_map: dict[str, EntityKnowledgeView],
        self_id: str,
        mentioned: dict[str, int],
        mentioned_ids: set[str],
        picked_facts: list[WorldFact],
        picked_rels: list[EntityRelation],
        wh_query: bool,
    ) -> tuple[list[WorldEntity], dict[str, str]]:
        ctx_entities: list[WorldEntity] = []
        entity_labels: dict[str, str] = {}
        fact_subjs = {f.subject_entity_id for f in picked_facts}
        ordered_mentioned = sorted(mentioned_ids, key=lambda eid: (-mentioned[eid], eid))
        for eid in ordered_mentioned:
            if len(ctx_entities) >= self._config.max_context_entities:
                break
            ent = entities_by_id[eid]
            ent_view = view_map.get(eid)
            fam = self._familiarity_for(eid, self_id, view_map)
            has_picked = eid in fact_subjs or any(
                eid in (r.subject_entity_id, r.object_entity_id) for r in picked_rels
            )
            note = ent_view.relation_summary.strip() if ent_view is not None else ""
            work = pack.work_aliases[0] if pack.work_aliases and eid in pack.work_members else ""
            informative = bool(work) or has_picked or bool(note) or (wh_query and (fam != "public_only" or ent.summary_zh))
            if not informative or ent.entity_type not in ("person", "unit", "organization", "school"):
                continue
            parts = [f"角色认知：{_FAM_LABELS.get(fam, fam)}"]
            if work:
                parts.append(f"原作《{work}》")
            if note:
                parts.append(note)
            if not has_picked and ent.summary_zh and not note and (not work or wh_query):
                parts.append(f"公开简介：{ent.summary_zh}")
            ctx_entities.append(ent)
            entity_labels[eid] = "；".join(parts)
        return ctx_entities, entity_labels

    def _apply_char_budget(
        self,
        *,
        picked_facts: list[WorldFact],
        fact_labels: dict[str, str],
        picked_rels: list[EntityRelation],
        picked_events: list[WorldCanonEvent],
        event_labels: dict[str, str],
        ctx_entities: list[WorldEntity],
        entity_labels: dict[str, str],
    ) -> None:
        def _est_chars() -> int:
            total = sum(len(f.fact_text) + len(fact_labels.get(f.id, "")) + 20 for f in picked_facts)
            total += sum(len(r.fact_text) + 20 for r in picked_rels)
            total += sum(len(e.summary) + len(e.title) + 30 for e in picked_events)
            total += sum(len(entity_labels.get(e.id, "")) + len(e.name_zh) + 30 for e in ctx_entities)
            return total

        while _est_chars() > self._config.max_total_chars:
            if picked_events:
                drop = picked_events.pop()
                event_labels.pop(drop.id, None)
            elif len(picked_rels) > 1:
                picked_rels.pop()
            elif len(picked_facts) > 1:
                drop_f = picked_facts.pop()
                fact_labels.pop(drop_f.id, None)
            else:
                break

    @staticmethod
    def _build_fact_traces(
        *,
        scored_facts: list[tuple[float, int, WorldFact, str, bool, bool]],
        picked_facts: list[WorldFact],
        entities_by_id: dict[str, WorldEntity],
    ) -> list[WorldFactTrace]:
        score_map = {item[2].id: item[0] for item in scored_facts}
        return [
            WorldFactTrace(
                fact_id=f.id,
                title=f"{entities_by_id[f.subject_entity_id].name_zh}:{f.predicate}",
                score=round(score_map.get(f.id, 0.0), 4),
            )
            for f in picked_facts
        ]
