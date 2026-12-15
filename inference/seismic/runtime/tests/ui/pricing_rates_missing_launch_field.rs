use seismic_runtime::api::measure::pricing::{Format, Rates};

// Negative control (H2): Omitting a required calibrated rate field (`launch`)
// from the workflow/call pricing contract `Rates` must fail compilation.
fn incomplete_pricing_rates() -> Rates {
    Rates {
        activation: Format("f16"),
        weights: Vec::new(),
        flops: Vec::new(),
        history: Vec::new(),
        decode: None,
    }
}

fn main() {
    let _ = incomplete_pricing_rates;
}
