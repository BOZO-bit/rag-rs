/// Split text into chunks of at most `max_chars` characters.
/// Paragraphs (blank-line separated) are packed together; a paragraph longer
/// than `max_chars` is split on word boundaries.
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    // Windows files end lines with "\r\n"; without this, "\n\n" never matches
    // and paragraphs are not detected.
    let text = text.replace("\r\n", "\n");

    for para in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        for piece in split_long(para, max_chars) {
            let needed = if current.is_empty() { piece.len() } else { current.len() + 2 + piece.len() };
            if needed > max_chars && !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            if !current.is_empty() {
                current.push_str("\n\n");
            }
            current.push_str(&piece);
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn split_long(para: &str, max_chars: usize) -> Vec<String> {
    if para.len() <= max_chars {
        return vec![para.to_string()];
    }
    let mut pieces = Vec::new();
    let mut cur = String::new();
    for word in para.split_whitespace() {
        if !cur.is_empty() && cur.len() + 1 + word.len() > max_chars {
            pieces.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        pieces.push(cur);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_text_gives_no_chunks() {
        assert!(chunk_text("  \n\n  ", 100).is_empty());
    }

    #[test]
    fn short_paragraphs_are_packed_together() {
        let c = chunk_text("one\n\ntwo\n\nthree", 100);
        assert_eq!(c, vec!["one\n\ntwo\n\nthree"]);
    }

    #[test]
    fn paragraphs_split_when_over_limit() {
        let c = chunk_text("aaaa\n\nbbbb\n\ncccc", 10);
        assert_eq!(c, vec!["aaaa\n\nbbbb", "cccc"]);
    }

    #[test]
    fn windows_line_endings_chunk_like_unix() {
        let unix = "aaaa\n\nbbbb\n\ncccc";
        let windows = "aaaa\r\n\r\nbbbb\r\n\r\ncccc";
        assert_eq!(chunk_text(windows, 10), chunk_text(unix, 10));
        assert_eq!(chunk_text(windows, 10), vec!["aaaa\n\nbbbb", "cccc"]);
    }

    #[test]
    fn long_paragraph_splits_on_words_and_respects_limit() {
        let text = "alpha beta gamma delta epsilon zeta";
        let c = chunk_text(text, 12);
        assert!(c.iter().all(|x| x.len() <= 12), "{c:?}");
        assert_eq!(c.join(" "), text);
    }
}
