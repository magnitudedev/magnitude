//! Subgroup execution guarantees shared by device discovery, source
//! properties, planning, emission, and live pipeline formation.

/// The KHR cooperative-matrix correctness probe uses a 32-lane subgroup.
/// This is a condition of that probe, not a condition of opening a device.
pub const VULKAN_MATRIX_PROBE_WIDTH: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedSubgroupWidth(pub u32);

impl std::fmt::Display for UnsupportedSubgroupWidth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "subgroup width {} is neither guaranteed nor requestable",
            self.0
        )
    }
}

impl std::error::Error for UnsupportedSubgroupWidth {}

/// Semantic launch contract. Pinning a width may need no pipeline pNext
/// on fixed-width hardware. SPIR-V 1.6 also makes varying width implicit
/// and guarantees full subgroups for aligned compute workgroups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SubgroupStageMode {
    /// No width selection. For SPIR-V before 1.6 the driver default applies.
    #[default]
    DeviceDefault,
    /// The shader is correct at every supported subgroup size.
    Varying { require_full_subgroups: bool },
    /// The shader requires this exact width, independent of driver preferences.
    Pinned { size: u32, require_full_subgroups: bool },
}

impl SubgroupStageMode {
    pub const fn required_width(self) -> Option<u32> {
        match self {
            Self::Pinned { size, .. } => Some(size),
            Self::DeviceDefault | Self::Varying { .. } => None,
        }
    }

    /// Stable representation shared by lowered-code and artifact cache keys.
    pub const fn cache_key(self) -> [u8; 5] {
        let tag = match self {
            Self::DeviceDefault => 0,
            Self::Varying { require_full_subgroups: false } => 1,
            Self::Pinned { require_full_subgroups: false, .. } => 2,
            Self::Pinned { require_full_subgroups: true, .. } => 3,
            Self::Varying { require_full_subgroups: true } => 4,
        };
        let [a, b, c, d] = match self.required_width() {
            Some(width) => width.to_le_bytes(),
            None => [0; 4],
        };
        [tag, a, b, c, d]
    }

    pub fn from_cache_key([tag, a, b, c, d]: [u8; 5]) -> Option<Self> {
        let size = u32::from_le_bytes([a, b, c, d]);
        match tag {
            0 if size == 0 => Some(Self::DeviceDefault),
            1 | 4 if size == 0 => Some(Self::Varying { require_full_subgroups: tag == 4 }),
            2 | 3 if size.is_power_of_two() => Some(Self::Pinned {
                size,
                require_full_subgroups: tag == 3,
            }),
            _ => None,
        }
    }
}

/// Hardware subgroup / warp / SIMD-group execution contract.
///
/// Replaces fixed `[u32; 2]` min/max width assumptions with an explicit
/// legality witness distinguishing no-subgroup targets, fixed-width hardware,
/// requestable size sets (e.g. Vulkan `VK_EXT_subgroup_size_control`), and
/// runtime-variable domains (e.g. unpinned SPIR-V 1.6).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SubgroupContract {
    /// No subgroup / warp execution model; reductions lower through workgroup
    /// or thread-local memory.
    #[default]
    NoSubgroup,
    /// Hardware executes every subgroup at one guaranteed fixed lane count
    /// (e.g. 32-lane warp/SIMD-group or fixed 64-lane wave).
    GuaranteedFixed(u32),
    /// Target supports requesting widths in `sizes` via pipeline/kernel
    /// metadata, in preference order. This grants no unpinned guarantee.
    RequestableSet {
        sizes: Vec<u32>,
        /// True when full-subgroup guarantees (`REQUIRE_FULL_SUBGROUPS`) are
        /// supported (requires workgroup X dimension divisible by width).
        require_full_subgroups: bool,
    },
    /// Subgroup width is a runtime uniform in `min..=max` and cannot be
    /// hardcoded in lane-index arithmetic.
    VariableDomain { min: u32, max: u32 },
    /// Fully explicit subgroup width & execution-control contract.
    ///
    /// Separates guaranteed fixed hardware width from pipeline-creation pinning
    /// permission (`can_pin_size_at_pipeline_creation`), varying subgroup size
    /// execution (`allows_varying_subgroup_size`), full-subgroup guarantees
    /// (`supports_require_full_subgroups`), uniform control flow
    /// (`uniform_control_flow`), and maximal reconvergence (`maximal_reconvergence`).
    Explicit {
        /// Guaranteed fixed hardware width when `min_width == max_width`, or `None`.
        fixed_width: Option<u32>,
        /// Minimum legal subgroup width (power of two).
        min_width: u32,
        /// Maximum legal subgroup width (power of two).
        max_width: u32,
        /// Requestable widths in preference order. An empty list grants no widths.
        #[serde(default)]
        requestable_sizes: Vec<u32>,
        /// True iff the compute stage allows pinning `requiredSubgroupSize` at pipeline creation.
        /// Fixed width alone does NOT imply pin permission.
        #[serde(default)]
        can_pin_size_at_pipeline_creation: bool,
        /// True iff pipelines may execute with varying subgroup sizes (`ALLOW_VARYING_SUBGROUP_SIZE`).
        #[serde(default)]
        allows_varying_subgroup_size: bool,
        /// True iff `REQUIRE_FULL_SUBGROUPS` (`computeFullSubgroups`) is supported.
        #[serde(default)]
        supports_require_full_subgroups: bool,
        /// True iff `VK_KHR_shader_subgroup_uniform_control_flow` is enabled.
        #[serde(default)]
        uniform_control_flow: bool,
        /// True iff `VK_KHR_shader_maximal_reconvergence` is enabled.
        #[serde(default)]
        maximal_reconvergence: bool,
    },
}

impl SubgroupContract {
    /// True iff compute pipelines may pin `requiredSubgroupSize` at pipeline creation.
    ///
    /// Guaranteed fixed hardware width does NOT imply pipeline-creation pin permission.
    pub fn can_pin_size_at_pipeline_creation(&self) -> bool {
        self.requestable_widths()
            .iter()
            .any(|&w| self.can_pin_width(w))
    }

    /// True iff pipelines may execute with runtime-varying subgroup widths.
    pub fn allows_varying_subgroup_size(&self) -> bool {
        match self {
            Self::NoSubgroup | Self::GuaranteedFixed(_) => false,
            Self::RequestableSet { sizes, .. } => sizes.len() > 1,
            Self::VariableDomain { min, max } => min < max,
            Self::Explicit {
                allows_varying_subgroup_size,
                ..
            } => *allows_varying_subgroup_size,
        }
    }

    /// True iff `REQUIRE_FULL_SUBGROUPS` (`computeFullSubgroups`) is supported.
    pub fn supports_require_full_subgroups(&self) -> bool {
        match self {
            Self::NoSubgroup | Self::VariableDomain { .. } => false,
            Self::GuaranteedFixed(_) => true,
            Self::RequestableSet {
                require_full_subgroups,
                ..
            } => *require_full_subgroups,
            Self::Explicit {
                supports_require_full_subgroups,
                ..
            } => *supports_require_full_subgroups,
        }
    }

    /// True iff subgroup uniform control flow (`VK_KHR_shader_subgroup_uniform_control_flow`)
    /// is witnessed on this context.
    pub fn uniform_control_flow(&self) -> bool {
        match self {
            Self::Explicit {
                uniform_control_flow,
                ..
            } => *uniform_control_flow,
            Self::NoSubgroup
            | Self::GuaranteedFixed(_)
            | Self::RequestableSet { .. }
            | Self::VariableDomain { .. } => false,
        }
    }

    /// True iff maximal reconvergence (`VK_KHR_shader_maximal_reconvergence`)
    /// is witnessed on this context.
    pub fn maximal_reconvergence(&self) -> bool {
        match self {
            Self::Explicit {
                maximal_reconvergence,
                ..
            } => *maximal_reconvergence,
            Self::NoSubgroup
            | Self::GuaranteedFixed(_)
            | Self::RequestableSet { .. }
            | Self::VariableDomain { .. } => false,
        }
    }

    /// Unpinned execution requires an actual fixed-width guarantee. In
    /// particular a list of requestable sizes says nothing about this mode.
    pub fn effective_unpinned_fixed_width(&self) -> Option<u32> {
        let width = match self {
            Self::GuaranteedFixed(w) => *w,
            Self::VariableDomain { min, max } if min == max => *min,
            Self::Explicit {
                fixed_width,
                min_width,
                max_width,
                allows_varying_subgroup_size,
                ..
            } if min_width == max_width
                && !allows_varying_subgroup_size
                && fixed_width.is_none_or(|w| w == *min_width) =>
            {
                *min_width
            }
            _ => return None,
        };
        width.is_power_of_two().then_some(width)
    }

    fn requestable_widths(&self) -> &[u32] {
        match self {
            Self::RequestableSet { sizes, .. } => sizes,
            Self::Explicit {
                can_pin_size_at_pipeline_creation: true,
                requestable_sizes,
                ..
            } => requestable_sizes,
            _ => &[],
        }
    }

    /// True iff compute pipelines may legally pin `requiredSubgroupSize = width`.
    pub fn can_pin_width(&self, width: u32) -> bool {
        width.is_power_of_two()
            && self.requestable_widths().contains(&width)
            && match self {
                Self::Explicit {
                    min_width,
                    max_width,
                    ..
                } => {
                    min_width.is_power_of_two()
                        && max_width.is_power_of_two()
                        && (*min_width..=*max_width).contains(&width)
                }
                _ => true,
            }
    }

    /// A fixed-width implementation can run either unpinned at a guaranteed
    /// width or under an explicitly permitted pipeline request.
    pub fn supports_fixed_width(&self, width: u32) -> bool {
        self.launch_pin(Some(width)).is_ok()
    }

    /// Distinct widths legal for fixed lane arithmetic, in preference order.
    /// Power-of-two widths are themselves disjoint bits of the visited set.
    pub fn fixed_widths(&self) -> impl Iterator<Item = u32> + '_ {
        let mut seen = 0u32;
        self.effective_unpinned_fixed_width()
            .into_iter()
            .chain(
                self.requestable_widths()
                    .iter()
                    .copied()
                    .filter(move |&w| self.can_pin_width(w)),
            )
            .filter(move |&w| {
                let new = seen & w == 0;
                seen |= w;
                new
            })
    }

    pub fn preferred_fixed_width(&self) -> Option<u32> {
        self.fixed_widths().next()
    }

    /// Logical participant width for algorithms which can run without
    /// subgroup instructions. One denotes independent threads, never a pin.
    pub fn fixed_width_or_scalar(&self) -> u32 {
        self.preferred_fixed_width().unwrap_or(1)
    }

    /// Fixed widths for implementations that use every lane. Pinning a
    /// width alone does not guarantee that every lane is active.
    pub fn full_widths(&self) -> impl Iterator<Item = u32> + '_ {
        self.fixed_widths()
            .filter(|&w| w > 1 && self.supports_require_full_subgroups())
    }

    /// Logical width for a full-lane algorithm with an independent route.
    pub fn full_width_or_scalar(&self) -> u32 {
        self.full_widths().next().unwrap_or(1)
    }

    /// Divisor for the X dimension of a full-subgroup launch. Without a
    /// fixed width, alignment must cover every possible subgroup size.
    pub fn full_subgroup_divisor(&self, width: Option<u32>) -> Option<u32> {
        if !self.supports_require_full_subgroups() {
            return None;
        }
        match width.or_else(|| self.effective_unpinned_fixed_width()) {
            Some(w) => self.supports_fixed_width(w).then_some(w),
            None if self.allows_varying_subgroup_size() => self.max_width(),
            None => None,
        }
    }

    /// A full-subgroup requirement applies to X, not total workgroup threads.
    pub fn can_require_full_subgroups(&self, width: u32, local_x: u32) -> bool {
        local_x > 0
            && self
                .full_subgroup_divisor(Some(width))
                .is_some_and(|divisor| local_x.is_multiple_of(divisor))
    }

    /// Bounds for resource accounting, including unpinnable runtime sizes.
    /// Neither endpoint is permission to emit a fixed-width instruction.
    pub fn width_bounds(&self) -> Option<[u32; 2]> {
        let [min, max] = match self {
            Self::NoSubgroup => return None,
            Self::GuaranteedFixed(w) => [*w, *w],
            Self::RequestableSet { sizes, .. } => [*sizes.iter().min()?, *sizes.iter().max()?],
            Self::VariableDomain { min, max } => [*min, *max],
            Self::Explicit {
                min_width,
                max_width,
                ..
            } => [*min_width, *max_width],
        };
        (min.is_power_of_two() && max.is_power_of_two() && min <= max).then_some([min, max])
    }

    pub fn min_width(&self) -> Option<u32> {
        self.width_bounds().map(|[min, _]| min)
    }

    pub fn max_width(&self) -> Option<u32> {
        self.width_bounds().map(|[_, max]| max)
    }

    /// Resolve a fixed-width implementation's launch requirement to an
    /// actual pipeline request. Independent work and fixed hardware use
    /// no request, including where the same width could also be pinned.
    pub fn launch_pin(
        &self,
        required: Option<u32>,
    ) -> Result<Option<u32>, UnsupportedSubgroupWidth> {
        match required {
            None => Ok(None),
            Some(w) if self.effective_unpinned_fixed_width() == Some(w) => Ok(None),
            Some(w) if self.can_pin_width(w) => Ok(Some(w)),
            Some(requested) => Err(UnsupportedSubgroupWidth(requested)),
        }
    }
}

/// Compute subgroup controls from Vulkan 1.3
/// and `VK_EXT_subgroup_size_control`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VulkanSubgroupCapabilities {
    pub default_subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    pub subgroup_size_control: bool,
    pub required_subgroup_size_in_compute: bool,
    pub compute_full_subgroups: bool,
    pub basic: bool,
    pub vote: bool,
    pub ballot: bool,
    pub shuffle: bool,
    pub arithmetic: bool,
    pub quad: bool,
    pub uniform_control_flow: bool,
    pub maximal_reconvergence: bool,
}

// The device-property interface exposes subgroup_width as a count.
// Formation identity below records the complete execution contract.
impl serde::Serialize for VulkanSubgroupCapabilities {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u64(self.get())
    }
}

impl VulkanSubgroupCapabilities {
    /// Every reported field contributes to formation and property identity.
    pub fn identity(&self) -> String {
        let Self {
            default_subgroup_size,
            min_subgroup_size,
            max_subgroup_size,
            max_compute_workgroup_subgroups,
            subgroup_size_control,
            required_subgroup_size_in_compute,
            compute_full_subgroups,
            basic,
            vote,
            ballot,
            shuffle,
            arithmetic,
            quad,
            uniform_control_flow,
            maximal_reconvergence,
        } = *self;
        format!(
            "{default_subgroup_size}/{min_subgroup_size}/{max_subgroup_size}/{max_compute_workgroup_subgroups}/\
             {subgroup_size_control}/{required_subgroup_size_in_compute}/{compute_full_subgroups}/\
             {basic}/{vote}/{ballot}/{shuffle}/{arithmetic}/{quad}/{uniform_control_flow}/{maximal_reconvergence}"
        )
    }

    /// All power-of-two subgroup sizes requestable via
    /// `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` in compute stages.
    fn requestable_sizes(&self) -> Vec<u32> {
        if !(self.subgroup_size_control && self.required_subgroup_size_in_compute) {
            return Vec::new();
        }
        let min = self.min_subgroup_size;
        let max = self.max_subgroup_size;
        if min == 0 || max < min || !min.is_power_of_two() || !max.is_power_of_two() {
            return Vec::new();
        }
        let mut sizes = Vec::new();
        let mut cur = min;
        while cur <= max {
            sizes.push(cur);
            match cur.checked_mul(2) {
                Some(next) => cur = next,
                None => break,
            }
        }
        sizes
    }

    /// The compiler, device-property projection and pipeline creation all
    /// consume this contract. Vulkan permits every power of two in the
    /// reported interval only when the compute stage grants size control.
    pub fn contract(&self) -> SubgroupContract {
        let min = self.min_subgroup_size;
        let max = self.max_subgroup_size;
        let mut sizes = self.requestable_sizes();
        // Preserve the established preference for the width exercised by
        // the matrix probe, then the driver's native preference.
        if let Some(i) = sizes
            .iter()
            .position(|&w| w == VULKAN_MATRIX_PROBE_WIDTH)
            .or_else(|| sizes.iter().position(|&w| w == self.default_subgroup_size))
        {
            sizes[..=i].rotate_right(1);
        }
        SubgroupContract::Explicit {
            fixed_width: (min == max && min.is_power_of_two()).then_some(min),
            min_width: min,
            max_width: max,
            can_pin_size_at_pipeline_creation: !sizes.is_empty(),
            requestable_sizes: sizes,
            allows_varying_subgroup_size: self.subgroup_size_control && min != max,
            supports_require_full_subgroups: self.compute_full_subgroups,
            uniform_control_flow: self.uniform_control_flow,
            maximal_reconvergence: self.maximal_reconvergence,
        }
    }

    /// Numeric source-language projection. A scalar participant issues no
    /// cooperative subgroup operations. The range is never used as a pin.
    pub fn get(&self) -> u64 {
        u64::from(self.contract().fixed_width_or_scalar())
    }

    /// True iff pinning `requiredSubgroupSize = pinned_width` for `total_threads`
    /// satisfies VUID 02756 (`total_threads <= pinned_width * maxComputeWorkgroupSubgroups`).
    pub fn satisfies_max_workgroup_subgroups(&self, pinned_width: u32, total_threads: u32) -> bool {
        if !self.contract().can_pin_width(pinned_width) || total_threads == 0 {
            return false;
        }
        if self.max_compute_workgroup_subgroups == 0 {
            return true;
        }
        (total_threads as u64)
            <= (pinned_width as u64).saturating_mul(self.max_compute_workgroup_subgroups as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subgroup_reversed_request_order_is_not_a_minimum() {
        let contract = SubgroupContract::RequestableSet {
            sizes: vec![64, 32, 64],
            require_full_subgroups: false,
        };
        assert_eq!(contract.width_bounds(), Some([32, 64]));
        assert_eq!(contract.fixed_widths().collect::<Vec<_>>(), [64, 32]);
        assert_eq!(contract.preferred_fixed_width(), Some(64));
        assert_eq!(contract.effective_unpinned_fixed_width(), None);
        assert_eq!(contract.launch_pin(Some(64)), Ok(Some(64)));
        assert_eq!(contract.launch_pin(None), Ok(None));
        assert_eq!(contract.full_width_or_scalar(), 1);
        assert!(!contract.can_require_full_subgroups(64, 128));
    }

    #[test]
    fn subgroup_bounds_do_not_grant_pinning() {
        let explicit = |can_pin, sizes| SubgroupContract::Explicit {
            fixed_width: None,
            min_width: 16,
            max_width: 64,
            requestable_sizes: sizes,
            can_pin_size_at_pipeline_creation: can_pin,
            allows_varying_subgroup_size: true,
            supports_require_full_subgroups: true,
            uniform_control_flow: false,
            maximal_reconvergence: false,
        };
        for contract in [
            SubgroupContract::VariableDomain { min: 16, max: 64 },
            explicit(false, vec![32, 64]),
            explicit(true, vec![]),
        ] {
            assert_eq!(contract.width_bounds(), Some([16, 64]));
            assert!(!contract.can_pin_size_at_pipeline_creation());
            assert_eq!(contract.fixed_widths().next(), None);
            assert_eq!(contract.fixed_width_or_scalar(), 1);
            for width in [1, 16, 32, 64] {
                assert!(!contract.supports_fixed_width(width));
                assert!(!contract.can_require_full_subgroups(width, 128));
            }
        }
        let varying = explicit(false, vec![]);
        assert_eq!(varying.full_subgroup_divisor(None), Some(64));
        assert_eq!(varying.full_subgroup_divisor(Some(32)), None);
        let pinned = explicit(true, vec![128, 64, 48, 32]);
        assert_eq!(pinned.fixed_widths().collect::<Vec<_>>(), [64, 32]);
        assert!(pinned.can_require_full_subgroups(64, 128));
        assert!(!pinned.supports_fixed_width(16));
    }

    #[test]
    fn subgroup_empty_domain_has_no_implicit_width() {
        for contract in [
            SubgroupContract::RequestableSet {
                sizes: vec![],
                require_full_subgroups: true,
            },
            SubgroupContract::NoSubgroup,
            SubgroupContract::GuaranteedFixed(0),
            SubgroupContract::VariableDomain { min: 64, max: 32 },
        ] {
            assert_eq!(contract.width_bounds(), None);
            assert_eq!(contract.effective_unpinned_fixed_width(), None);
            assert_eq!(contract.preferred_fixed_width(), None);
            assert!(!contract.supports_fixed_width(1));
        }
    }

    #[test]
    fn subgroup_contract_enforces_x_dim_full_subgroup_legality_and_variable_domains() {
        let fixed_32 = SubgroupContract::GuaranteedFixed(32);
        assert_eq!(fixed_32.launch_pin(Some(32)), Ok(None));
        assert!(fixed_32.supports_fixed_width(32));
        assert!(!fixed_32.supports_fixed_width(64));
        assert!(fixed_32.can_require_full_subgroups(32, 64));
        assert!(!fixed_32.can_require_full_subgroups(32, 16));

        // RequestableSet (e.g. Intel Xe [8, 16, 32] or RDNA3 [32, 64]):
        // X-dim 16 with width 32 is illegal even if local_y = 8 (total W = 128).
        let req_set = SubgroupContract::RequestableSet {
            sizes: vec![8, 16, 32],
            require_full_subgroups: true,
        };
        assert!(req_set.supports_fixed_width(8));
        assert!(req_set.supports_fixed_width(16));
        assert!(req_set.supports_fixed_width(32));
        assert!(!req_set.supports_fixed_width(64));
        assert!(req_set.can_require_full_subgroups(16, 16));
        assert!(!req_set.can_require_full_subgroups(32, 16));
        assert_eq!(req_set.min_width(), Some(8));
        assert_eq!(req_set.max_width(), Some(32));

        // VariableDomain cannot guarantee fixed width or full subgroups when min < max.
        let var_dom = SubgroupContract::VariableDomain { min: 16, max: 64 };
        assert!(!var_dom.supports_fixed_width(32));
        assert!(!var_dom.can_require_full_subgroups(32, 64));
        assert_eq!(var_dom.preferred_fixed_width(), None);
        assert_eq!(var_dom.min_width(), Some(16));
        assert_eq!(var_dom.max_width(), Some(64));

        // NoSubgroup rejects all subgroup widths.
        assert!(!SubgroupContract::NoSubgroup.supports_fixed_width(32));
        assert_eq!(SubgroupContract::NoSubgroup.min_width(), None);
    }
}
