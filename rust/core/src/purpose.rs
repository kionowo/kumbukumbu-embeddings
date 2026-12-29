//! Telling a query apart from a document, for the models that need it told.
//!
//! Most models here treat both alike — all-MiniLM, OpenAI's `text-embedding-3-*`,
//! `mistral-embed`. Some do not, and the good local ones are among them: E5 was
//! trained with `"query: "` and `"passage: "` in front of its inputs and its own
//! documentation says omitting them degrades performance; BGE puts an
//! instruction on the query and leaves the passage bare; Arctic-embed likewise.
//!
//! What makes this worth a mechanism rather than a note is the failure mode.
//! Embedding a query as though it were a passage **does not error**. The vector
//! simply lands in a different region of the space from the passages it is
//! meant to be compared against, and retrieval gets quietly worse. Nothing in a
//! log, nothing in a test that checks shapes.
//!
//! So this module is built around two refusals rather than a default that
//! guesses:
//!
//! * a model whose name says it is asymmetric, configured as symmetric, is
//!   refused at construction — before a single vector is written — with the
//!   names of the three things the caller could have said instead;
//! * a text that already carries the prefix this crate is about to add is
//!   refused at the call, because `"query: query: …"` is a third region of the
//!   space again, and that one arrives when a product and this crate both do
//!   the marking.
//!
//! The convention also joins what [`EmbeddingProvider::name`] reports, so a
//! vector space pinned to that string is invalidated when the marking changes.
//! Vectors written under one convention and searched under another is the same
//! defect as a model swapped in place, and it is a defect in the data: it
//! survives the deployment that caused it.
//!
//! [`EmbeddingProvider::name`]: crate::EmbeddingProvider::name

use crate::{Error, Result};

/// What a text is for, where the model treats the two differently.
///
/// `#[non_exhaustive]` because a third kind is plausible — kumbukumbu-asmis already
/// embeds classification poles, which are neither.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Purpose {
    /// Something being stored, to be found later.
    Document,
    /// Something being searched with.
    Query,
}

impl Purpose {
    /// For the recipe string and for logs.
    pub fn as_str(&self) -> &'static str {
        match self {
            Purpose::Document => "document",
            Purpose::Query => "query",
        }
    }
}

/// How a model wants a query told apart from a document.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prefixes {
    /// The model treats both alike, so nothing is added. OpenAI, Mistral and
    /// all-MiniLM are here.
    Symmetric,
    /// A string per purpose, prepended by this crate.
    PerPurpose {
        /// Goes in front of a document. May be empty — BGE leaves documents
        /// bare and marks only the query.
        document: String,
        /// Goes in front of a query.
        query: String,
    },
    /// The caller marks its own texts, and this crate adds nothing.
    ///
    /// Says something a `Symmetric` setting cannot: that somebody thought
    /// about it. The construction check below accepts this on an asymmetric
    /// model and refuses `Symmetric`.
    CallerApplies,
}

impl Prefixes {
    /// E5's convention: `"query: "` and `"passage: "`, from its own model card.
    pub fn e5() -> Self {
        Prefixes::PerPurpose {
            document: "passage: ".to_string(),
            query: "query: ".to_string(),
        }
    }

    /// BGE's English convention: an instruction on the query, nothing on the
    /// document.
    pub fn bge_en() -> Self {
        Prefixes::PerPurpose {
            document: String::new(),
            query: "Represent this sentence for searching relevant passages: ".to_string(),
        }
    }

    /// What this crate adds in front of a text for `purpose`.
    pub fn prefix_for(&self, purpose: Purpose) -> &str {
        match (self, purpose) {
            (Prefixes::PerPurpose { document, .. }, Purpose::Document) => document,
            (Prefixes::PerPurpose { query, .. }, Purpose::Query) => query,
            _ => "",
        }
    }

    /// What goes in a provider's reported name, so the marking is part of the
    /// recipe a stored vector space is pinned to.
    ///
    /// `PerPurpose` is identified by its two strings and not by a label: two
    /// conventions that differ only in wording still produce different vectors,
    /// and a label would hide that.
    pub fn recipe(&self) -> String {
        match self {
            Prefixes::Symmetric => "sym".to_string(),
            Prefixes::CallerApplies => "caller".to_string(),
            Prefixes::PerPurpose { document, query } => {
                format!("pre({document}|{query})")
            }
        }
    }

    /// Apply to a batch, refusing a text that is already marked.
    ///
    /// The refusal is the point. A product that prefixes its own queries and
    /// then asks a configured-`PerPurpose` provider to do it again produces
    /// `"query: query: …"`, which is neither a query nor a document as the
    /// model understands them — and nothing would have said so.
    pub fn apply(&self, texts: &[String], purpose: Purpose) -> Result<Vec<String>> {
        let prefix = self.prefix_for(purpose);
        if prefix.is_empty() {
            return Ok(texts.to_vec());
        }
        let mut out = Vec::with_capacity(texts.len());
        for (i, text) in texts.iter().enumerate() {
            if text.starts_with(prefix) {
                return Err(Error::Permanent(format!(
                    "input {i} already begins with {prefix:?}, the prefix this \
                     provider adds for a {}. Prefixing it twice puts the vector \
                     in a third region of the space and nothing downstream would \
                     report it. Either stop marking the text before it gets here, \
                     or configure the provider with `Prefixes::CallerApplies`",
                    purpose.as_str()
                )));
            }
            out.push(format!("{prefix}{text}"));
        }
        Ok(out)
    }
}

/// Model-name markers of a model that wants its queries told apart.
///
/// Matched against a lowercased name. Deliberately short: each entry is a
/// family whose own documentation says the prefixes are required, and a marker
/// matched by accident costs a refusal the caller can answer, never a silent
/// wrong vector.
const ASYMMETRIC_MARKERS: &[(&str, &str)] = &[
    ("e5", "Prefixes::e5()"),
    ("bge", "Prefixes::bge_en()"),
    ("arctic-embed", "Prefixes::e5()"),
    ("gte-multilingual", "Prefixes::e5()"),
];

/// Refuse a model that looks asymmetric while configured as symmetric.
///
/// Called at construction, before any vector exists. The alternative is a
/// deployment that indexes and searches with mismatched markings and finds out
/// from a complaint about search quality months later, by which time the
/// vectors are the problem and not the configuration.
///
/// `CallerApplies` passes: it is the caller saying they have handled it.
pub fn check_marking_is_decided(model_name: &str, prefixes: &Prefixes) -> Result<()> {
    if !matches!(prefixes, Prefixes::Symmetric) {
        return Ok(());
    }
    let lower = model_name.to_ascii_lowercase();
    for (marker, suggestion) in ASYMMETRIC_MARKERS {
        if lower.contains(marker) {
            return Err(Error::Permanent(format!(
                "{model_name} looks like a {marker} model, and those are trained \
                 with a query marked differently from a passage — embedding a \
                 query as a passage does not fail, it just retrieves worse, \
                 quietly. Say which it is: `{suggestion}` to have this crate \
                 mark them, or `Prefixes::CallerApplies` if your own code does. \
                 If the name is a coincidence and the model really is symmetric, \
                 `Prefixes::CallerApplies` says so too."
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_symmetric_model_is_left_alone() {
        let p = Prefixes::Symmetric;
        let texts = vec!["hello".to_string()];

        assert_eq!(p.apply(&texts, Purpose::Query).unwrap(), texts);
        assert_eq!(p.prefix_for(Purpose::Query), "");
    }

    #[test]
    fn e5_marks_a_query_and_a_passage_differently() {
        let p = Prefixes::e5();
        let texts = vec!["the cat".to_string()];

        assert_eq!(
            p.apply(&texts, Purpose::Query).unwrap(),
            vec!["query: the cat"]
        );
        assert_eq!(
            p.apply(&texts, Purpose::Document).unwrap(),
            vec!["passage: the cat"]
        );
    }

    #[test]
    fn bge_marks_only_the_query() {
        let p = Prefixes::bge_en();
        let texts = vec!["the cat".to_string()];

        assert_eq!(p.apply(&texts, Purpose::Document).unwrap(), texts);
        assert!(p.apply(&texts, Purpose::Query).unwrap()[0].ends_with("the cat"));
        assert!(p.apply(&texts, Purpose::Query).unwrap()[0].starts_with("Represent"));
    }

    #[test]
    fn a_text_already_marked_is_refused_rather_than_marked_twice() {
        // This is the failure of doing it in both places, and it is silent
        // without this check.
        let p = Prefixes::e5();
        let already = vec!["query: the cat".to_string()];

        let refused = p
            .apply(&already, Purpose::Query)
            .expect_err("a second prefix is a third region of the space");
        let said = refused.to_string();

        assert!(said.contains("already begins with"), "{said}");
        assert!(said.contains("CallerApplies"), "{said}");
    }

    #[test]
    fn caller_applies_adds_nothing_and_says_somebody_decided() {
        let p = Prefixes::CallerApplies;
        let already = vec!["query: the cat".to_string()];

        // No refusal: the caller owns the marking, so a marked text is expected.
        assert_eq!(p.apply(&already, Purpose::Query).unwrap(), already);
    }

    #[test]
    fn an_asymmetric_model_left_symmetric_is_refused_at_construction() {
        for name in [
            "intfloat/multilingual-e5-large",
            "BAAI/bge-base-en-v1.5",
            "snowflake-arctic-embed-l",
        ] {
            let refused = check_marking_is_decided(name, &Prefixes::Symmetric)
                .expect_err("{name} is asymmetric and nothing said so");
            let said = refused.to_string();
            assert!(said.contains("retrieves worse"), "{name}: {said}");
        }
    }

    #[test]
    fn a_decision_either_way_passes() {
        let name = "intfloat/multilingual-e5-large";

        check_marking_is_decided(name, &Prefixes::e5()).expect("this crate marks them");
        check_marking_is_decided(name, &Prefixes::CallerApplies).expect("the caller marks them");
    }

    #[test]
    fn a_symmetric_model_needs_no_decision() {
        check_marking_is_decided("all-MiniLM-L6-v2", &Prefixes::Symmetric)
            .expect("nothing about MiniLM asks for marking");
        check_marking_is_decided("text-embedding-3-small", &Prefixes::Symmetric)
            .expect("nor OpenAI");
    }

    #[test]
    fn the_recipe_changes_when_the_marking_changes() {
        // What a stored vector space is pinned to. Two conventions differing
        // only in wording still produce different vectors.
        let a = Prefixes::e5().recipe();
        let b = Prefixes::bge_en().recipe();

        assert_ne!(a, b);
        assert_ne!(a, Prefixes::Symmetric.recipe());
        assert_ne!(
            Prefixes::Symmetric.recipe(),
            Prefixes::CallerApplies.recipe()
        );
    }
}
