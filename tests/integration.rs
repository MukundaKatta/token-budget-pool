use std::sync::Arc;
use std::thread;
use token_budget_pool::{BudgetPool, Caps};

#[test]
fn unconstrained_accepts_everything() {
    let p = BudgetPool::unconstrained();
    p.record(1_000_000, 500_000, 100.0).unwrap();
    p.record(1_000_000, 500_000, 100.0).unwrap();
    let t = p.totals();
    assert_eq!(t.input_tokens, 2_000_000);
    assert_eq!(t.calls, 2);
}

#[test]
fn input_cap_blocks_at_boundary() {
    let p = BudgetPool::with_caps(Caps {
        max_input_tokens: Some(1000),
        ..Default::default()
    });
    p.record(800, 0, 0.0).unwrap();
    let err = p.record(201, 0, 0.0).unwrap_err();
    assert_eq!(err.cap, "input_tokens");
    // Totals unchanged after rejection.
    assert_eq!(p.totals().input_tokens, 800);
}

#[test]
fn output_cap_blocks() {
    let p = BudgetPool::with_caps(Caps {
        max_output_tokens: Some(500),
        ..Default::default()
    });
    assert_eq!(p.record(0, 600, 0.0).unwrap_err().cap, "output_tokens");
}

#[test]
fn total_cap_blocks_when_split_fits_separately() {
    let p = BudgetPool::with_caps(Caps {
        max_total_tokens: Some(1000),
        ..Default::default()
    });
    p.record(700, 200, 0.0).unwrap();
    let err = p.record(50, 100, 0.0).unwrap_err();
    assert_eq!(err.cap, "total_tokens");
}

#[test]
fn cost_cap_blocks() {
    let p = BudgetPool::with_caps(Caps {
        max_cost_usd: Some(1.0),
        ..Default::default()
    });
    p.record(0, 0, 0.9).unwrap();
    assert_eq!(p.record(0, 0, 0.2).unwrap_err().cap, "cost_usd");
}

#[test]
fn reset_clears_totals() {
    let p = BudgetPool::with_caps(Caps {
        max_input_tokens: Some(100),
        ..Default::default()
    });
    p.record(50, 0, 0.0).unwrap();
    p.reset();
    p.record(80, 0, 0.0).unwrap();
}

#[test]
fn total_cap_not_bypassed_by_token_overflow() {
    // Regression: a record large enough to overflow u64 must not wrap
    // around to a small value and slip past the input cap.
    let p = BudgetPool::with_caps(Caps {
        max_input_tokens: Some(1000),
        ..Default::default()
    });
    let err = p.record(u64::MAX, 2, 0.0).unwrap_err();
    assert_eq!(err.cap, "input_tokens");
    // Totals must remain untouched after the rejection.
    assert_eq!(p.totals().total_tokens(), 0);
    assert_eq!(p.totals().calls, 0);
}

#[test]
fn total_cap_not_bypassed_when_split_overflows() {
    // Input and output each fit their (absent) caps but together overflow
    // u64; the total cap must still reject rather than wrap.
    let p = BudgetPool::with_caps(Caps {
        max_total_tokens: Some(1000),
        ..Default::default()
    });
    let err = p.record(u64::MAX - 1, 5, 0.0).unwrap_err();
    assert_eq!(err.cap, "total_tokens");
    assert_eq!(p.totals().total_tokens(), 0);
}

#[test]
fn total_tokens_saturates_instead_of_panicking() {
    let p = BudgetPool::unconstrained();
    p.record(u64::MAX, 0, 0.0).unwrap();
    p.record(0, 10, 0.0).unwrap();
    // input + output would overflow; saturate at u64::MAX instead.
    assert_eq!(p.totals().total_tokens(), u64::MAX);
}

#[test]
fn nan_cost_is_rejected_and_does_not_poison_totals() {
    // Regression: a NaN cost compared against a cap is always `false`, so an
    // unchecked NaN would slip past the cost cap and poison the running total
    // (every later comparison against NaN is then `false` too). It must be
    // rejected outright with the totals left untouched.
    let p = BudgetPool::with_caps(Caps {
        max_cost_usd: Some(1.0),
        ..Default::default()
    });
    assert_eq!(p.record(0, 0, f64::NAN).unwrap_err().cap, "cost_usd");
    assert_eq!(p.totals().cost_usd, 0.0);
    assert_eq!(p.totals().calls, 0);
    // The cap still works afterwards.
    p.record(0, 0, 0.9).unwrap();
    assert_eq!(p.record(0, 0, 0.2).unwrap_err().cap, "cost_usd");
}

#[test]
fn infinite_cost_is_rejected() {
    let p = BudgetPool::unconstrained();
    assert_eq!(p.record(0, 0, f64::INFINITY).unwrap_err().cap, "cost_usd");
    assert_eq!(p.totals().calls, 0);
}

#[test]
fn negative_cost_is_rejected() {
    // A negative cost would refund spend and let a caller slip back under the
    // budget; reject it without mutating state.
    let p = BudgetPool::with_caps(Caps {
        max_cost_usd: Some(1.0),
        ..Default::default()
    });
    p.record(0, 0, 0.9).unwrap();
    assert_eq!(p.record(0, 0, -0.5).unwrap_err().cap, "cost_usd");
    assert_eq!(p.totals().cost_usd, 0.9);
    assert_eq!(p.totals().calls, 1);
}

#[test]
fn zero_cost_is_accepted() {
    let p = BudgetPool::with_caps(Caps {
        max_cost_usd: Some(1.0),
        ..Default::default()
    });
    p.record(0, 0, 0.0).unwrap();
    assert_eq!(p.totals().calls, 1);
}

#[test]
fn concurrent_records_are_safe() {
    let p = Arc::new(BudgetPool::with_caps(Caps {
        max_input_tokens: Some(10_000),
        ..Default::default()
    }));
    let mut handles = vec![];
    for _ in 0..10 {
        let p = p.clone();
        handles.push(thread::spawn(move || {
            // 10 threads * 100 records each * 1 input token = 1000 — fits.
            for _ in 0..100 {
                p.record(1, 0, 0.0).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let t = p.totals();
    assert_eq!(t.input_tokens, 1000);
    assert_eq!(t.calls, 1000);
}
