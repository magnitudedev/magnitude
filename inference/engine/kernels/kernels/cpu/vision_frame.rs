// vision_frame on CPU (contract and portable body in vision.seismic): one
// work item per output row, copying the cell or learned boundary row selected
// by layout[row] (or zeros for class padding).

#[inline(always)]
fn vision_frame<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let h = cx.dim_h() as usize;
    let code = cx.arg_layout().get([row]);
    let result = cx.result_0();
    // SAFETY: each work item writes its own row.
    let mut out = unsafe { result.span_mut([row, 0], h) };
    let src: Option<&[f32]> = if code >= 0 {
        Some(cx.arg_cells().row([code as usize, 0]))
    } else if code == -1 && cx.dim_ns() == 1 {
        Some(cx.arg_start().row([0, 0]))
    } else if code == -2 && cx.dim_nr() == 1 {
        Some(cx.arg_row_end().row([0, 0]))
    } else if code == -3 && cx.dim_ne() == 1 {
        Some(cx.arg_end().row([0, 0]))
    } else {
        None
    };
    match src {
        Some(values) => {
            for (target, &value) in out.iter_mut().zip(values.iter()) {
                target.set(value);
            }
        }
        None => {
            for target in out.iter_mut() {
                target.set(0.0);
            }
        }
    }
}
