// Estimate the pixels actually covered by the 16:9 video, rather than relying
// on a browser network hint. OrbitScene falls back on a sustained stall.
export function resolveOrbitQuality(width, height, density = 1, saveData = false) {
  if (saveData) return 648;
  const portrait = width / height <= 1.1;
  const frameHeight = portrait ? Math.min(height * .74, width * 1.1) : height;
  const pixels = Math.max(width, frameHeight * 16 / 9) * density;
  if (width <= 760) return pixels > 1250 ? 1080 : 648;
  return pixels > 2050 ? 2160 : 1080;
}
