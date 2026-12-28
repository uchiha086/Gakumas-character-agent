"""Exact per-speaker turn totals, rebuilt at open and maintained by the single writer.

No persistent schema change. Undo, source removal, cascade and a failed transaction
affect the in-memory projection in precisely the same transaction as messages.
"""

SPEAKER_TOTALS = """
CREATE TEMP TABLE IF NOT EXISTS speaker_totals(
    session_id TEXT NOT NULL, speaker_id TEXT NOT NULL, total INTEGER NOT NULL,
    PRIMARY KEY(session_id, speaker_id)
) WITHOUT ROWID;
DELETE FROM speaker_totals;
INSERT INTO speaker_totals
    SELECT session_id, speaker_id, COUNT(*) FROM messages WHERE role='user'
    GROUP BY session_id, speaker_id;
CREATE TEMP TRIGGER IF NOT EXISTS count_user_message AFTER INSERT ON messages
WHEN new.role='user'
BEGIN
    INSERT INTO speaker_totals VALUES(new.session_id, new.speaker_id, 1)
        ON CONFLICT(session_id, speaker_id) DO UPDATE SET total=total+1;
END;
CREATE TEMP TRIGGER IF NOT EXISTS uncount_user_message AFTER DELETE ON messages
WHEN old.role='user'
BEGIN
    UPDATE speaker_totals SET total=total-1
        WHERE session_id=old.session_id AND speaker_id=old.speaker_id;
    DELETE FROM speaker_totals WHERE session_id=old.session_id AND speaker_id=old.speaker_id AND total<=0;
END;
CREATE TEMP TRIGGER IF NOT EXISTS recount_user_message AFTER UPDATE OF session_id, speaker_id, role ON messages
BEGIN
    UPDATE speaker_totals SET total=total-1
        WHERE old.role='user' AND session_id=old.session_id AND speaker_id=old.speaker_id;
    DELETE FROM speaker_totals WHERE session_id=old.session_id AND speaker_id=old.speaker_id AND total<=0;
    INSERT INTO speaker_totals SELECT new.session_id, new.speaker_id, 1 WHERE new.role='user'
        ON CONFLICT(session_id, speaker_id) DO UPDATE SET total=total+1;
END;
"""
