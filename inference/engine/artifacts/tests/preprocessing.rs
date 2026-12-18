use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use magnitude_artifacts::{ImageProcessor, ImageProcessorConfig, ImageResize, Resampling};
use std::io::Cursor;

fn configured(patch: usize, merge: usize, resize: ImageResize) -> ImageProcessor {
    ImageProcessor::new(ImageProcessorConfig {
        resize,
        resampling: Resampling::Bicubic,
        patch,
        merge,
        frames: 2,
        mean: [0.0; 3],
        std: [1.0; 3],
    })
    .unwrap()
}

fn processor(patch: usize, merge: usize, min_pixels: usize, max_pixels: usize) -> ImageProcessor {
    configured(
        patch,
        merge,
        ImageResize::PixelBounds {
            min_pixels,
            max_pixels,
        },
    )
}

#[test]
fn smart_resize_uses_half_to_even_and_pixel_bounds() {
    let value = processor(16, 2, 65_536, 16_777_216);
    assert_eq!(value.resized_size(48, 80).unwrap(), (224, 352));
    assert_eq!(value.resized_size(80, 80).unwrap(), (256, 256));
    assert!(value.resized_size(1, 201).is_err());

    let downscale = processor(16, 2, 1, 32 * 32);
    assert_eq!(downscale.resized_size(128, 64).unwrap(), (32, 32));
}

/// Expected canvases from transformers 5.17 `Glm5NextImageProcessor`
/// (`smart_resize` with a 28-pixel cell, 16 to 8000 tokens), and the padding
/// it leaves black before normalization (a 100 x 300 image on a 112 x 308
/// canvas).
#[test]
fn padded_canvas_rounds_up_and_pads_with_black() {
    let bounds = ImageResize::PaddedCanvas {
        min_pixels: 12_544,
        max_pixels: 6_272_000,
    };
    let value = configured(14, 2, bounds);
    for (source, expected) in [
        ((448, 560), (448, 560)),
        ((100, 300), (112, 308)),
        ((30, 40), (112, 140)),
        ((5000, 3000), (3220, 1932)),
        ((13, 2600), (28, 2604)),
        ((1000, 1000), (1008, 1008)),
        ((2000, 5000), (1568, 3920)),
        ((3000, 4000), (2156, 2884)),
    ] {
        assert_eq!(value.resized_size(source.0, source.1).unwrap(), expected, "{source:?}");
    }

    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(RgbImage::from_pixel(300, 100, Rgb([255, 255, 255])))
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();
    let mean = [0.5f32; 3];
    let unit = ImageProcessor::new(ImageProcessorConfig {
        resize: bounds,
        resampling: Resampling::Bicubic,
        patch: 14,
        merge: 2,
        frames: 2,
        mean,
        std: [0.25; 3],
    })
    .unwrap();
    let prepared = unit.prepare(&[encoded.into_inner()]).unwrap();
    let pixels = prepared
        .tensors()
        .iter()
        .find(|tensor| tensor.name() == "pixel_values")
        .unwrap();
    let values = pixels
        .data()
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect::<Vec<_>>();
    // White content normalizes to 2, the padding (black) to -2.
    assert!(values.iter().all(|value| (*value - 2.0).abs() < 1e-6 || (*value + 2.0).abs() < 1e-6));
    assert!(values.iter().any(|value| *value > 1.0) && values.iter().any(|value| *value < -1.0));
    let row_width = pixels.shape()[1];
    assert_eq!(pixels.shape()[0], 8 * 22);
    // The last cell row's patches (row 7) lie below the content's last pixel
    // row 99 (patch row 7 spans rows 98 to 111): its first rows hold content.
    let last = values.chunks_exact(row_width).last().unwrap();
    assert!(last.iter().any(|value| *value < -1.0));
}

/// Expected sizes from transformers 5.17 `Gemma4ImageProcessor`
/// (`get_aspect_ratio_preserving_size`, patch 16, pooling 3, 280 soft
/// tokens).
#[test]
fn patch_budget_preserves_aspect_within_the_patch_count() {
    let value = configured(16, 3, ImageResize::PatchBudget { max_patches: 2520 });
    for (source, expected) in [
        ((480, 640), (672, 912)),
        ((1000, 1010), (768, 768)),
        ((100, 1500), (192, 3072)),
        ((1500, 100), (3072, 192)),
        ((224, 224), (768, 768)),
        ((768, 1024), (672, 912)),
        ((517, 803), (624, 960)),
    ] {
        assert_eq!(value.resized_size(source.0, source.1).unwrap(), expected, "{source:?}");
    }
}

/// Expected sizes from transformers 5.17 `MuseGlimmerImageProcessor`
/// (`smart_resize`, 28-pixel cells, 4096 cells), including the ties its
/// `min` over a `set` of candidates breaks by CPython's set order
/// (1000 × 1000: 36 × 36 cells before 35 × 35).
#[test]
fn cell_budget_picks_the_closest_aspect_in_python_set_order() {
    let value = configured(14, 2, ImageResize::CellBudget { max_cells: 4096 });
    for (source, expected) in [
        ((480, 640), (476, 644)),
        ((1000, 1010), (1008, 1008)),
        ((1000, 1000), (1008, 1008)),
        ((896, 896), (896, 896)),
        ((3000, 4000), (1540, 2044)),
        ((100, 1500), (112, 1512)),
        ((28, 28), (28, 28)),
        ((517, 803), (504, 784)),
        ((1210, 1190), (1232, 1204)),
    ] {
        assert_eq!(value.resized_size(source.0, source.1).unwrap(), expected, "{source:?}");
    }
}

/// Expected sizes from the released Nemotron 3.5 Omni processor
/// (`NemotronH_Omni_Reasoning_V3ImageProcessor._compute_target_patches`,
/// patch 16, pixel-shuffle factor 2, 1024 to 13312 patches), including its
/// half-to-even `round(n + 0.5)` (48 pixels: 4 patches) and the scale-up to
/// the minimum.
#[test]
fn patch_bounds_follow_the_nemotron_omni_tile() {
    let value = configured(
        16,
        2,
        ImageResize::PatchBounds {
            min_patches: 1_024,
            max_patches: 13_312,
        },
    );
    for (source, expected) in [
        ((512, 512), (512, 512)),
        ((480, 640), (480, 640)),
        ((48, 48), (512, 512)),
        ((1000, 1010), (1024, 1024)),
        ((3000, 4000), (1600, 2112)),
        ((100, 1500), (160, 1888)),
        ((1500, 100), (1888, 160)),
        ((517, 803), (544, 832)),
        ((20, 4000), (64, 5728)),
        ((720, 1280), (736, 1280)),
        ((2048, 2048), (1824, 1856)),
        ((33, 47), (512, 512)),
        ((1080, 1920), (1088, 1920)),
        ((300, 200), (640, 448)),
    ] {
        assert_eq!(value.resized_size(source.0, source.1).unwrap(), expected, "{source:?}");
    }
    // A budget bounded to the minimum keeps the tile within it.
    let bounded = configured(
        16,
        2,
        ImageResize::PatchBounds {
            min_patches: 512,
            max_patches: 512,
        },
    );
    let (height, width) = bounded.resized_size(3000, 4000).unwrap();
    assert!((height / 16) * (width / 16) <= 512 && height % 32 == 0 && width % 32 == 0);
}

#[test]
fn decode_normalize_and_patchify_follow_merged_block_order() {
    let mut source = RgbImage::new(4, 4);
    for y in 0..4 {
        for x in 0..4 {
            source.put_pixel(x, y, Rgb([(y * 4 + x) as u8, 64, 255]));
        }
    }
    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(source)
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();

    let prepared = processor(1, 2, 16, 16)
        .prepare(&[encoded.into_inner()])
        .unwrap();
    assert_eq!(prepared.processor().len(), 64);
    let values = prepared
        .tensors()
        .iter()
        .find(|tensor| tensor.name() == "pixel_values")
        .unwrap();
    assert_eq!(values.shape(), [16, 6]);
    let floats = values
        .data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    let first_channel = floats.chunks_exact(6).map(|row| row[0]).collect::<Vec<_>>();
    let expected_order =
        [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15].map(|value| value as f32 / 255.0);
    assert_eq!(first_channel, expected_order);
    assert!(floats
        .chunks_exact(6)
        .all(|row| row[0] == row[1] && row[2] == row[3] && row[4] == row[5]));

    let grid = prepared
        .tensors()
        .iter()
        .find(|tensor| tensor.name() == "image_grid_thw")
        .unwrap();
    assert_eq!(grid.shape(), [1, 3]);
    assert_eq!(
        grid.data()
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>(),
        vec![1, 4, 4]
    );
}

#[test]
fn transparency_is_composited_over_white() {
    let mut source = RgbaImage::new(4, 4);
    for (x, _, pixel) in source.enumerate_pixels_mut() {
        *pixel = if x < 2 { Rgba([0, 0, 0, 0]) } else { Rgba([0, 0, 0, 255]) };
    }
    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(source)
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();

    let prepared = processor(1, 2, 16, 16)
        .prepare(&[encoded.into_inner()])
        .unwrap();
    let values = prepared
        .tensors()
        .iter()
        .find(|tensor| tensor.name() == "pixel_values")
        .unwrap();
    let mut first_channel = values
        .data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>()
        .chunks_exact(6)
        .map(|row| row[0])
        .collect::<Vec<_>>();
    first_channel.sort_by(f32::total_cmp);
    assert_eq!(first_channel, [[0.0; 8], [1.0; 8]].concat());
}

#[test]
fn processor_identity_covers_every_numeric_constant() {
    let base = processor(1, 2, 16, 16);
    let changed = processor(1, 2, 16, 32);
    assert_ne!(base.identity(), changed.identity());
    assert_eq!(base.identity(), processor(1, 2, 16, 16).identity());
}

#[test]
fn bicubic_resize_preserves_pil_rgb_quantization() {
    let mut source = RgbImage::new(3, 3);
    for y in 0..3 {
        for x in 0..3 {
            source.put_pixel(x, y, Rgb([(x * 71 + y * 13) as u8, 97, 203]));
        }
    }
    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(source)
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();
    let prepared = processor(1, 2, 16, 16)
        .prepare(&[encoded.into_inner()])
        .unwrap();
    let pixels = prepared
        .tensors()
        .iter()
        .find(|tensor| tensor.name() == "pixel_values")
        .unwrap();
    for value in pixels
        .data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
    {
        assert!((value * 255.0 - (value * 255.0).round()).abs() <= 2.0e-5);
    }
}

#[test]
fn oversized_preparation_is_refused_before_resizing_or_slicing() {
    let mut bytes = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([255, 0, 0])))
        .write_to(&mut bytes, ImageFormat::Png)
        .unwrap();
    for resize in [
        ImageResize::PixelBounds { min_pixels: 1 << 28, max_pixels: 1 << 28 },
        ImageResize::Slices { resolution: 16_384, max_slices: 9 },
    ] {
        let error = configured(1, 1, resize)
            .prepare(&[bytes.get_ref().clone()])
            .unwrap_err();
        assert!(error.contains("prepared image pixels exceed capacity"), "{error}");
    }
}

#[test]
fn framed_token_budget_matches_deepseek41_grid_padding_and_bf16_rounding() {
    let proc = configured(
        14,
        3,
        ImageResize::FramedTokenBudget {
            min_pixels: 295_936,
            max_tokens: 1024,
        },
    );
    // 1. Nominal 672x672 (48x48 patches = 16x16 cells -> 16*17 + 2 = 274 tokens).
    assert_eq!(proc.resized_size(672, 672).unwrap(), (672, 672));

    // 2. Non-multiple-of-3 patch grid: 600x600 (>= min_pixels) -> ceil to patch 14 = 602x602 (43x43 patches).
    assert_eq!(proc.resized_size(600, 600).unwrap(), (602, 602));

    // 3. Below min_pixels (295936 = 544^2): 100x200 upscales by sqrt(295936 / 20000) ~= 3.84666
    //    -> h = int(100 * r) = 384 -> ceil(384/14)*14 = 392, w = int(200 * r) = 769 -> ceil(769/14)*14 = 770.
    assert_eq!(proc.resized_size(100, 200).unwrap(), (392, 770));
    // Transposed: 200x100 -> (770, 392).
    assert_eq!(proc.resized_size(200, 100).unwrap(), (770, 392));

    // 4. Above max_tokens = 1024: large square 2000x2000 shrinks to fit H_c*(W_c+1)+2 <= 1024.
    //    ratio = 1.0 -> max_w_f = sqrt(1022.25) - 0.5 = 31.4726 -> floor = 31 cells -> 31*42 = 1302 px.
    //    31 * 32 + 2 = 994 <= 1024.
    assert_eq!(proc.resized_size(2000, 2000).unwrap(), (1302, 1302));

    // 5. Transposed large asymmetric aspect: 1000x3000 vs 3000x1000 have different framed token counts
    //    (because newlines scale with H_c, not W_c), so their solved sizes are not simple transposes.
    let (h_wide, w_wide) = proc.resized_size(1000, 3000).unwrap();
    let (h_tall, w_tall) = proc.resized_size(3000, 1000).unwrap();
    for (bh, bw) in [(h_wide, w_wide), (h_tall, w_tall)] {
        assert_eq!(bh % 14, 0);
        assert_eq!(bw % 14, 0);
        let ch = (bh / 14).div_ceil(3);
        let cw = (bw / 14).div_ceil(3);
        assert!(ch * (cw + 1) + 2 <= 1024, "({bh}, {bw}) exceeded 1024 tokens");
    }
    assert!(w_wide > h_wide && h_tall > w_tall);

    // 6. Centered gray-127 padding + patch-raster order + BF16 rounding on a small synthetic budget.
    let small = ImageProcessor::new(ImageProcessorConfig {
        resize: ImageResize::FramedTokenBudget {
            min_pixels: 0,
            max_tokens: 64,
        },
        resampling: Resampling::Bicubic,
        patch: 14,
        merge: 3,
        frames: 1,
        mean: [0.5, 0.5, 0.5],
        std: [0.5, 0.5, 0.5],
    })
    .unwrap();
    // 14x20 white image -> canvas (14, 28); im_ratio = 20/14 < dest_ratio = 28/14 -> content (14, 20),
    // off_x = round((28 - 20) * 0.5) = 4, so columns 0..4 and 24..28 are gray 127!
    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(RgbImage::from_pixel(20, 14, Rgb([255, 255, 255])))
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();
    let prepared = small.prepare(&[encoded.into_inner()]).unwrap();
    let grids = prepared
        .tensors()
        .iter()
        .find(|t| t.name() == "image_grid_thw")
        .unwrap();
    let grid: Vec<i64> = grids
        .data()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(grid, vec![1, 1, 2]); // 1x2 patch grid (not divisible by merge=3!)
    let pixels = prepared
        .tensors()
        .iter()
        .find(|t| t.name() == "pixel_values")
        .unwrap();
    assert_eq!(pixels.shape(), &[2, 3 * 14 * 14]);
    let vals: Vec<f32> = pixels
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    // Every normalized pixel must be BF16-rounded (low 16 bits zero).
    assert!(vals.iter().all(|v| v.to_bits() & 0xffff == 0));
    // Column 0 of patch (0, 0) is gray-127 padding: (127/255 - 0.5)/0.5 rounded to BF16.
    let expected_gray = {
        let v = (127.0f32 / 255.0 - 0.5) / 0.5;
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        f32::from_bits(bits.wrapping_add(0x7fff + lsb) & 0xffff_0000)
    };
    assert_eq!(vals[0].to_bits(), expected_gray.to_bits());
    // Column 4 of patch (0, 0) is white content (+1.0).
    assert_eq!(vals[4], 1.0);
    // Column 13 of patch (0, 1) (x = 27) is right gray-127 padding.
    let patch1_base = 3 * 14 * 14;
    assert_eq!(vals[patch1_base + 13].to_bits(), expected_gray.to_bits());
}

#[test]
fn longest_edge_resize_aligns_to_cells_and_caps_longest_side() {
    // Pixtral / Mistral 5: patch = 14, merge = 2 (cell = 28), max_size = 1540 (55 * 28).
    let proc = ImageProcessor::new(ImageProcessorConfig {
        resize: ImageResize::LongestEdge { max_size: 1540 },
        resampling: Resampling::BicubicF32,
        patch: 14,
        merge: 2,
        frames: 1,
        mean: [0.48145466, 0.4578275, 0.40821073],
        std: [0.26862954, 0.26130258, 0.27577711],
    })
    .unwrap();

    for (source, expected) in [
        // Exact multiples of cell=28 within 1540 stay unchanged.
        ((28, 28), (28, 28)),
        ((448, 560), (448, 560)),
        ((1540, 1540), (1540, 1540)),
        // Smaller than 1540: ceil to multiples of 28.
        ((1, 1), (28, 28)),
        ((100, 300), (112, 308)),
        ((480, 640), (504, 644)),
        ((1000, 1000), (1008, 1008)),
        // Larger than 1540: downscale by ratio = max(h, w) / 1540, floor, ceil to cell=28.
        ((3080, 1540), (1540, 784)),
        ((1540, 3080), (784, 1540)),
        ((2000, 4000), (784, 1540)),
        ((3000, 4000), (1176, 1540)),
        // High aspect ratio within the 200:1 processor bound: short side aligns to 1 cell (28).
        ((10, 1990), (28, 1540)),
    ] {
        assert_eq!(
            proc.resized_size(source.0, source.1).unwrap(),
            expected,
            "source={source:?}"
        );
    }
    // Aspect ratio exceeding 200:1 is rejected by processor validation.
    assert!(proc.resized_size(1, 10000).is_err());

    // When max_size is not a multiple of cell, aligned sides stay <= floor(max_size/cell)*cell.
    let non_multiple = configured(14, 2, ImageResize::LongestEdge { max_size: 1000 });
    assert_eq!(non_multiple.resized_size(1000, 1000).unwrap(), (980, 980));
    assert_eq!(non_multiple.resized_size(2000, 1000).unwrap(), (980, 504));

    // Rejects max_size smaller than one cell.
    assert!(ImageProcessor::new(ImageProcessorConfig {
        resize: ImageResize::LongestEdge { max_size: 27 },
        resampling: Resampling::BicubicF32,
        patch: 14,
        merge: 2,
        frames: 1,
        mean: [0.0; 3],
        std: [1.0; 3],
    })
    .is_err());
}

#[test]
fn bicubic_f32_matches_opencv_unclipped_float_taps_and_changes_identity() {
    // High-contrast step edge triggers negative bicubic lobes (a = -0.75) that
    // remain unclipped and unquantized in float32 (unlike PIL Bicubic RGB8).
    let mut source = RgbImage::new(4, 4);
    for y in 0..4 {
        for x in 0..4 {
            let v = if x < 2 { 0u8 } else { 255u8 };
            source.put_pixel(x, y, Rgb([v, v, v]));
        }
    }
    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(source)
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();
    let png = encoded.into_inner();

    let cfg = |resampling| ImageProcessorConfig {
        resize: ImageResize::LongestEdge { max_size: 8 },
        resampling,
        patch: 4,
        merge: 2,
        frames: 1,
        mean: [0.0; 3],
        std: [1.0; 3],
    };
    let f32_proc = ImageProcessor::new(cfg(Resampling::BicubicF32)).unwrap();
    let pil_proc = ImageProcessor::new(cfg(Resampling::Bicubic)).unwrap();
    assert_ne!(f32_proc.identity(), pil_proc.identity());

    let prepared = f32_proc.prepare(&[png]).unwrap();
    let pixels = prepared
        .tensors()
        .iter()
        .find(|t| t.name() == "pixel_values")
        .unwrap();
    let vals: Vec<f32> = pixels
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    // Output is 8x8 -> 2x2 patches of 4x4, 3 channels, 1 frame.
    assert_eq!(pixels.shape(), &[4, 3 * 16]);
    // Because the step edge is 0 -> 1 and OpenCV cubic (a = -0.75) overshoots
    // without [0, 1] clamping, we must observe values < 0.0 and > 1.0!
    assert!(vals.iter().any(|&v| v < -0.01), "expected negative overshoot in BicubicF32");
    assert!(vals.iter().any(|&v| v > 1.01), "expected >1.0 overshoot in BicubicF32");

    // Verify exact tap weight at x = 2 of 8 -> src = (2.5 * 4/8) - 0.5 = 0.75:
    // i0 = 0, f = 0.75, idx = [0, 0, 1, 2], pixels = [0, 0, 0, 1],
    // w3 = 1 - w0 - w1 - w2 = (-0.75)*(0.25^3 - 2*0.25^2 + 0.25)... wait: check exact formula!
    let a = -0.75f32;
    let f = 0.75f32;
    let w0 = ((a * (f + 1.0) - 5.0 * a) * (f + 1.0) + 8.0 * a) * (f + 1.0) - 4.0 * a;
    let w1 = ((a + 2.0) * f - (a + 3.0)) * f * f + 1.0;
    let omf = 1.0 - f;
    let w2 = ((a + 2.0) * omf - (a + 3.0)) * omf * omf + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    // Patch (0, 0) row 0, col 2 (channel 0) is vals[2] (since vertical pixels are constant, sum(ty.w) == 1).
    let expected_x2 = w3; // pixels at idx=[0,0,1,2] are [0, 0, 0, 1]
    assert!(
        (vals[2] - expected_x2).abs() < 1e-6,
        "got {}, expected {expected_x2}",
        vals[2]
    );
}
