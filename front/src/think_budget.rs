//! `thinking_token_budget` of a request: at most so many tokens of thinking, then `</think>`, then the answer.
//!
//! It uses the grammar hooks of the engine. Before the budget is used up they allow everything, so the engine draws the same
//! tokens as without a budget. The one row behind it allows only `</think>`, and the engine cuts drafts that go on.

use crate::json_schema::{AdvanceStatus, GrammarSession, SchemaMask, SchemaSession};
use crate::{encoding1214, ffi, tokenizer1214::BpeTokenizer1214, JsonVal};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const FIELD: &str = "thinking_token_budget";

#[derive(Clone)]
pub struct Budget {
    tokens: u32,
    think_end: i32,
    reached: Arc<AtomicBool>,
}

impl Budget {
    pub fn parse(value: Option<&JsonVal>, tokenizer: &BpeTokenizer1214, hooks: bool) -> Result<Option<Self>, String> {
        let tokens = match value {
            None | Some(JsonVal::Null) => return Ok(None),
            Some(JsonVal::Num(n)) => n.parse::<u32>().ok(),
            Some(_) => None,
        };
        let tokens = tokens.ok_or("Expected an integer >= 0")?;
        let think_end = tokenizer.special_token_id(encoding1214::THINK_END).filter(|&id| id >= 0 && hooks);
        let think_end = think_end.ok_or("This engine cannot end the thinking of a request (DS41_CAP_GRAMMAR_MASK or </think> is missing)")?;
        Ok(Some(Self { tokens, think_end, reached: Arc::default() }))
    }

    pub fn from_request(root: &JsonVal, tokenizer: &BpeTokenizer1214, hooks: bool) -> Result<Option<Self>, String> {
        Self::parse(root.get(FIELD), tokenizer, hooks)
    }

    /// A member for the answer, with a comma before it. Nothing if the request did not ask for a budget.
    pub fn json(this: &Option<Self>) -> String {
        this.as_ref().map_or(String::new(), |b| format!(",\"thinking_budget_reached\":{}", b.reached.load(Ordering::Acquire)))
    }
}

/// What the tokens of a request must keep to: a JSON schema, a budget for the thinking, or both.
#[derive(Clone)]
pub struct Constraint {
    schema: Option<Arc<SchemaMask>>,
    budget: Option<Budget>,
}

impl Constraint {
    /// `thinking`: the answer starts inside the thinking. Otherwise there is nothing to limit.
    pub fn new(schema: Option<Arc<SchemaMask>>, budget: &Option<Budget>, thinking: bool) -> Option<Self> {
        let budget = budget.clone().filter(|_| thinking);
        (schema.is_some() || budget.is_some()).then_some(Self { schema, budget })
    }

    /// None if nothing can happen: `max_tokens` ends the request before the budget does.
    pub fn hooks(&self, max_tokens: i32) -> Option<ffi::OwnedGrammarHooks> {
        let schema = self.schema.as_ref().map(|mask| SchemaSession::new(Arc::clone(mask)));
        match self.budget.clone().filter(|b| i64::from(b.tokens) < i64::from(max_tokens)) {
            Some(budget) => Some(BudgetSession { left: Some(budget.tokens as usize), budget, schema }.into_c_hooks()),
            None => schema.map(GrammarSession::into_c_hooks),
        }
    }
}

struct BudgetSession {
    budget: Budget,
    /// Tokens of thinking that may still come. None after `</think>`.
    left: Option<usize>,
    schema: Option<SchemaSession>,
}

impl GrammarSession for BudgetSession {
    fn build_verify_masks_into(&self, drafts: &[i32], words: usize, masks: &mut [u32], active: &mut [u8]) -> Result<(), ()> {
        let rows = drafts.len() + 1;
        let end = self.budget.think_end as usize;
        if active.len() < rows || masks.len() < rows.saturating_mul(words) || end / 32 >= words {
            return Err(());
        }
        match &self.schema {
            Some(schema) => schema.build_verify_masks_into(drafts, words, masks, active)?,
            None => active[..rows].fill(0),
        }
        // The row right behind the budget, if the drafts get there without a `</think>` of their own.
        let Some(last) = self.left.filter(|&n| n < rows && !drafts[..n].contains(&self.budget.think_end)) else { return Ok(()) };
        let mask = &mut masks[last * words..(last + 1) * words];
        mask.fill(0);
        mask[end / 32] = 1 << (end % 32);
        active[last] = 1;
        if drafts.get(last).is_some_and(|&d| d != self.budget.think_end) {
            active[last + 1..rows].fill(0); // never reached
        }
        Ok(())
    }

    fn advance_committed(&mut self, tokens: &[i32]) -> AdvanceStatus {
        for token in tokens {
            match self.left {
                Some(left) if *token == self.budget.think_end => {
                    self.budget.reached.store(left == 0, Ordering::Release);
                    self.left = None;
                }
                Some(0) => return AdvanceStatus::DeadEnd,
                Some(left) => self.left = Some(left - 1),
                None => {}
            }
            if let Some(schema) = &mut self.schema {
                let status = schema.advance_committed(std::slice::from_ref(token));
                if status != AdvanceStatus::Continue {
                    return status;
                }
            }
        }
        AdvanceStatus::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: i32 = 40;

    fn session(tokens: u32) -> BudgetSession {
        let budget = Budget { tokens, think_end: END, reached: Arc::default() };
        BudgetSession { left: Some(tokens as usize), budget, schema: None }
    }

    /// For each row: None = everything is allowed.
    fn rows(s: &BudgetSession, drafts: &[i32]) -> Vec<Option<Vec<i32>>> {
        let n = drafts.len() + 1;
        let (mut masks, mut active) = (vec![u32::MAX; n * 3], vec![7u8; n]);
        s.build_verify_masks_into(drafts, 3, &mut masks, &mut active).unwrap();
        let tokens = |row: &[u32]| (0..96).filter(|t| row[t / 32] >> (t % 32) & 1 == 1).map(|t| t as i32).collect();
        (0..n).map(|r| (active[r] == 1).then(|| tokens(&masks[r * 3..][..3]))).collect()
    }

    #[test]
    fn only_the_row_behind_the_budget_is_masked() {
        let only_end = || Some(vec![END]);
        let mut s = session(3);
        assert_eq!(rows(&s, &[]), [None]);
        assert_eq!(rows(&s, &[1, 2]), [None, None, None]);
        assert_eq!(rows(&s, &[1, 2, 3, 4, 5]), [None, None, None, only_end(), None, None]);
        assert_eq!(rows(&s, &[1, 2, 3, END, 5]), [None, None, None, only_end(), None, None]);
        assert_eq!(rows(&s, &[1, END, 3, 4, 5]), vec![None; 6], "the thinking ends before");
        assert_eq!(s.advance_committed(&[1, 2]), AdvanceStatus::Continue);
        assert_eq!(rows(&s, &[3, 4]), [None, only_end(), None]);
        assert_eq!(s.advance_committed(&[3]), AdvanceStatus::Continue);
        assert_eq!(rows(&s, &[4]), [only_end(), None]);
        assert!(!s.budget.reached.load(Ordering::Acquire));
        assert_eq!(s.advance_committed(&[END, 1, 2, 3, 4]), AdvanceStatus::Continue);
        assert!(s.budget.reached.load(Ordering::Acquire));
        assert_eq!(rows(&s, &[1, 2, 3, 4]), vec![None; 5], "the answer is free");
    }

    #[test]
    fn a_budget_of_zero_an_early_end_and_a_wrong_token() {
        let mut s = session(0);
        assert_eq!(rows(&s, &[1]), [Some(vec![END]), None]);
        assert_eq!(s.advance_committed(&[1]), AdvanceStatus::DeadEnd);
        let mut s = session(2);
        assert_eq!(s.advance_committed(&[1, END, 1, 1, 1]), AdvanceStatus::Continue);
        assert!(!s.budget.reached.load(Ordering::Acquire));
        // A vocabulary without the token cannot be masked.
        assert!(s.build_verify_masks_into(&[], 1, &mut [0], &mut [0]).is_err());
    }

    #[test]
    fn without_effect_there_are_no_hooks() {
        let budget = Some(session(8).budget);
        assert!(Constraint::new(None, &None, true).is_none());
        assert!(Constraint::new(None, &budget, false).is_none());
        let c = Constraint::new(None, &budget, true).unwrap();
        assert!(c.hooks(8).is_none() && c.hooks(9).is_some());
    }
}
