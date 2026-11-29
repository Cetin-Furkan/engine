// Slang 2026 Wide-Gamut Color Science Module (ITU-R BT.709 <-> ITU-R BT.2020 Linear Working Space).
// Every entry of k_mat_rec709_to_rec2020 is strictly positive (> 0), guaranteeing zero negative
// channel clipping inside VK_FORMAT_B10G11R11_UFLOAT_PACK32 HDR render targets while preserving
// full wide-gamut chromaticity across light-surface multiplication and multi-bounce GI.

static const float3x3 k_mat_rec709_to_rec2020 = float3x3(
    0.6274038959, 0.3292830384, 0.0433130657,
    0.0690972894, 0.9195403951, 0.0113623156,
    0.0163914389, 0.0880133079, 0.8955952532
);

static const float3x3 k_mat_rec2020_to_rec709 = float3x3(
     1.6604910021, -0.5876411388, -0.0728498633,
    -0.1245504745,  1.1328998971, -0.0083494226,
    -0.0181507634, -0.1005788980,  1.1187296614
);

float3 brdf_rec709_to_rec2020(float3 c709) {
    return max(mul(k_mat_rec709_to_rec2020, max(c709, float3(0.0))), float3(0.0));
}

float3 brdf_rec2020_to_rec709(float3 c2020) {
    return max(mul(k_mat_rec2020_to_rec709, max(c2020, float3(0.0))), float3(0.0));
}

float3 brdf_to_working_space(float3 c709, bool wide_gamut) {
    return wide_gamut ? brdf_rec709_to_rec2020(c709) : max(c709, float3(0.0));
}

float brdf_luma_709(float3 c) {
    return dot(max(c, float3(0.0)), float3(0.2126, 0.7152, 0.0722));
}

float brdf_luma_2020(float3 c) {
    return dot(max(c, float3(0.0)), float3(0.2627, 0.6780, 0.0593));
}
