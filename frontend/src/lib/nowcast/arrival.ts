/**
 * When the rain arrives, read off the served model's own percentages.
 *
 * The same definition as `dmi_nowcast_core/arrival.py`, computed here because
 * the percentages are already in the browser. Both are tested on one file of
 * numbers, `tests/fixtures/arrival_cases.json`; change them together.
 *
 * Put the point (0 min, 0) in front of P(rain within L) at the served leads.
 * The arrival is the minute where the piecewise-linear curve through them
 * first reaches half of its value at the longest lead. The ensemble's own ETA
 * — the first step with half of the members wet — is typically 10 minutes too
 * late beyond 20 minutes; this one is not.
 */

/** The longest first lead the curve may start with, minutes. */
export const MAX_FIRST_LEAD_MIN = 10;

/** The longest-lead probability from which an arrival is stated. */
export const MIN_LONGEST_P = 0.5;

/** One point of the curve: P(rain within `leadMin`), null when unknown. */
export interface CurvePoint {
	leadMin: number;
	p: number | null;
}

/**
 * Minutes until rain, counted from when the percentages were computed, or
 * null where no arrival is stated: the longest lead is below 50 %, a lead has
 * no number, or the model has no lead of 10 minutes or less (its first
 * segment would be a guess).
 *
 * `always` drops the 50 % condition. That is for a notification being sent,
 * which only the server does; it is here so the two definitions can be held
 * to the same cases.
 */
export function arrivalMin(points: readonly CurvePoint[], always = false): number | null {
	if (points.length === 0) return null;
	const curve = [...points].sort((a, b) => a.leadMin - b.leadMin);
	if (curve[0].leadMin > MAX_FIRST_LEAD_MIN) return null;
	const longest = curve[curve.length - 1].p;
	if (longest === null || !(longest > 0)) return null;
	if (!always && longest < MIN_LONGEST_P) return null;
	if (curve.some(({ p }) => p === null || !Number.isFinite(p))) return null;

	const half = longest / 2;
	let before = { leadMin: 0, p: 0 };
	for (const { leadMin, p } of curve) {
		if (p === null) return null;
		if (p >= half) {
			return before.leadMin + ((leadMin - before.leadMin) * (half - before.p)) / (p - before.p);
		}
		before = { leadMin, p };
	}
	return null;
}
