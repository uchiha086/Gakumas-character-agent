"""Classify local, public conversational callbacks without promoting them to facts."""
from __future__ import annotations

import re

from backend.engine.shared.config import ConversationConfig, GatesConfig
from backend.engine.shared.models import GroupContext


def _self_wording(text: str, group: GroupContext, rules: GatesConfig) -> bool:
    """Only a verified self-quote can establish how we used a word in this room."""
    if not group.reply_to_is_bot or not group.reply_to_excerpt or group.fact_check_mode:
        return False
    match = re.fullmatch(rules.reaction_self_wording, text.strip())
    if not match or any(re.search(rule, text) for rule in (
        rules.web_explicit, rules.web_search_trigger, rules.web_current_intent,
    )):
        return False
    term = match[1].strip()
    if len(term) < 2 or term.isdecimal() or re.fullmatch(rules.web_empty_subject, term):
        return False
    pattern = re.escape(term)
    if term.isascii():
        pattern = rf"(?<![a-z0-9_]){pattern}(?![a-z0-9_])"

    def contains_term(body: str) -> bool:
        body = re.sub(rules.reaction_quote_mention, " ", re.sub(rules.group_target_noise, " ", body))
        return bool(re.search(pattern, body, re.IGNORECASE))

    if not contains_term(group.reply_to_excerpt):
        return False
    # QQ may supply a scene index rather than the delivered ID. If present, a
    # matching local record must agree with both authorship and the quoted word.
    rows = [row for row in group.recent_messages if row.matches_reference(group.reply_to_message_id)]
    return not rows or (len(rows) == 1 and rows[0].is_self and contains_term(rows[0].content))


def _local_link(
    text: str, group: GroupContext, rules: GatesConfig, cfg: ConversationConfig, hint: str,
) -> str:
    rows = group.recent_messages
    if group.reply_to_excerpt and not group.reply_to_is_bot:
        return "quote_review" if re.fullmatch(rules.reaction_quote_review, text) else ""
    if _self_wording(text, group, rules):
        return "self_wording"
    if (len(rows) >= 2 and rows[-1].is_self and not rows[-2].is_bot
            and group.speaker_id and rows[-2].speaker_id == group.speaker_id
            and re.fullmatch(rules.reaction_confirm_term, text)):
        prior = rows[-2].content.partition("（引用：")[0]
        if re.search(rules.public_signature, prior):
            return "term_followup"
    if (re.search(rules.reaction_direct, text) and not re.search(rules.reaction_question, text)
            and (re.search(rules.reaction_visible, text)
                 or (hint == "report" and re.search(rules.reaction_implied, text)))
            and not re.search(rules.reaction_escalate, text)):
        return "reported_reaction"
    fragment = re.sub(rules.reaction_pause, "", text).strip()
    if (fragment != text and cfg.echo_min_chars <= len(fragment) <= cfg.topic_chars
            and rows and rows[-1].is_self and not re.search(rules.reaction_escalate, text)):
        prior = group.reply_to_excerpt if group.reply_to_is_bot and group.reply_to_excerpt else rows[-1].content
        tail = re.sub(rules.reaction_pause, "", prior.strip())
        clauses = re.split(rules.reaction_clause, re.split(rules.reaction_fragment, tail)[-1])
        if tail != prior.strip() and (clauses[-1].strip() == fragment or
                (hint in {"continue", "echo"} and clauses[-1].strip().endswith(fragment))):
            if not any(fragment in m.content for m in rows[-cfg.history_turns:-1] if not m.is_self):
                return "finish_echo"
    return ""


def group_reaction(
    question: str, group: GroupContext | None, rules: GatesConfig, cfg: ConversationConfig, hint: str = "",
) -> str:
    if not group or group.mode != "group" or not group.group_scope or not cfg.behavior:
        return ""
    if linked := _local_link(question, group, rules, cfg, hint):
        return linked
    if group.reply_to_is_bot and group.reply_to_excerpt:
        if (re.search(rules.reaction_hypothesis, group.reply_to_excerpt)
                and re.fullmatch(rules.reaction_ack, question)):
            return "hypothesis_reply"
    if (re.search(rules.reaction_report, question) and not re.search(rules.reaction_question, question)
            and not re.search(rules.reaction_escalate, question)):
        return "reported_reaction"
    if group.mentioned_names and re.fullmatch(rules.review_subject, question):
        return "member_review"
    if re.search(rules.reaction_address, question):
        return "familiar_address"
    if group.reply_to_excerpt and not group.reply_to_is_bot:
        return ""
    # Require aligned boundaries and sufficient coverage for partial quotes.
    target = "".join(question.split()).strip("。！？!?")
    if len(target) < cfg.echo_min_chars or len(target) > cfg.topic_chars:
        return ""
    authors = set()
    for item in group.recent_messages[-cfg.history_turns:]:
        sentences = re.split(rules.reaction_fragment, item.content)
        texts = [item.content, *sentences]
        if len(target) >= cfg.echo_clause_chars:
            for sentence in sentences:
                if len(target) >= cfg.echo_clause_ratio * len("".join(sentence.split())):
                    texts.extend(re.split(rules.reaction_clause, sentence))
        if any("".join(s.split()).strip("。！？!?") == target for s in texts):
            authors.add(("self" if item.is_self else "other", item.speaker_id))
    if len(authors) == 1:
        kind, speaker = authors.pop()
        if kind == "self" and (not re.search(rules.reaction_escalate, question)
                               or re.search(rules.reaction_hypothesis, question)):
            return "self_echo"
        if (kind == "other" and speaker and group.speaker_id and speaker != group.speaker_id
                and not re.search(rules.reaction_question, question)):
            return "peer_echo"
    return ""
