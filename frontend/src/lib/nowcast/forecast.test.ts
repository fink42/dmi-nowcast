/**
 * The server fallback's mapping, against a stubbed `fetch`.
 *
 * It has to produce the same shape as the client-side sampler, including the
 * fields it cannot answer — and the fields that matter most here are the
 * additive ones. `observed_mm_h` and `forecast_mm_h` are both absent from a
 * sidecar that predates them, and both absences have to arrive as something
 * the headline reads as "we do not know": null for the observation, an empty
 * series for the field, never `undefined` leaking through.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchPointForecast, withServedProbabilities } from './forecast';
import { NoDataError } from './manifest';

function stubFetch(responder: (url: string) => Response) {
	vi.stubGlobal('fetch', async (input: string | URL | Request) =>
		responder(typeof input === 'string' ? input : String(input))
	);
}

const json = (body: unknown, status = 200) =>
	new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

afterEach(() => vi.unstubAllGlobals());

/** A `/forecast` body from a sidecar that serves the observation. */
const BODY = {
	lat: 55.6761,
	lon: 12.5683,
	radar_ts_utc: '2026-08-28T12:00:00+00:00',
	n_members: 24,
	calibrated: true,
	calibration_fitted_at: '2026-08-01T00:00:00+00:00',
	per_lead: [
		{ lead_min: 10, p_rain: 0.62 },
		{ lead_min: 20, p_rain: null }
	],
	eta_min: 16,
	intensity_mm_h: 2.4,
	observed_mm_h: 1.2,
	generated_at_utc: '2026-08-28T12:01:30+00:00',
	forecast_mm_h: [
		{ lead_min: 0, valid_ts_utc: '2026-08-28T12:01:30+00:00', mm_h: 0.1 },
		{ lead_min: 10, valid_ts_utc: '2026-08-28T12:11:30+00:00', mm_h: 2.2 },
		{ lead_min: 20, valid_ts_utc: '2026-08-28T12:21:30+00:00', mm_h: null }
	],
	confidence: 0.72
};

describe('fetchPointForecast', () => {
	it('camel-cases the body, observation and rain field included', async () => {
		stubFetch(() => json(BODY));
		const forecast = await fetchPointForecast(55.6761, 12.5683);
		expect(forecast).toEqual({
			lat: 55.6761,
			lon: 12.5683,
			radarTsUtc: '2026-08-28T12:00:00+00:00',
			// The cycle's own stamp: the panel counts the ETA down from it.
			generatedAtUtc: '2026-08-28T12:01:30+00:00',
			perLead: [
				{ leadMin: 10, pRain: 0.62, pPost: null },
				{ leadMin: 20, pRain: null, pPost: null }
			],
			etaMin: 16,
			// No model number at any lead, so no arrival either.
			arrivalMin: null,
			arrivalFromUtc: '2026-08-28T12:01:30+00:00',
			intensityMmH: 2.4,
			observedMmH: 1.2,
			rainSeries: [
				{ leadMin: 0, validTsUtc: '2026-08-28T12:01:30+00:00', mmH: 0.1 },
				{ leadMin: 10, validTsUtc: '2026-08-28T12:11:30+00:00', mmH: 2.2 },
				{ leadMin: 20, validTsUtc: '2026-08-28T12:21:30+00:00', mmH: null }
			],
			motion: null,
			confidence: 0.72,
			calibrated: true,
			// A body without `probability_source` is a sidecar older than the
			// model: the curve is what it served, and saying so is not a guess.
			probabilitySource: 'curve',
			servedTruth: 'gauge',
			source: 'server'
		});
	});

	it('reads an older sidecar’s missing observation as null, not undefined', async () => {
		// The field is additive: a service deployed before it existed omits it
		// entirely, and the panel must fall back to the ETA rule there.
		const { observed_mm_h: _omitted, ...older } = BODY;
		stubFetch(() => json(older));
		const forecast = await fetchPointForecast(55.6761, 12.5683);
		expect(forecast!.observedMmH).toBeNull();
		expect('observedMmH' in forecast!).toBe(true);
		// An explicit null (nodata at this pixel) reads identically.
		stubFetch(() => json({ ...BODY, observed_mm_h: null }));
		expect((await fetchPointForecast(55.6761, 12.5683))!.observedMmH).toBeNull();
	});

	it('reads the arrival off the model’s percentages, with or without the server’s field', async () => {
		const perLead = (p: (number | null)[]) =>
			[10, 20, 30, 45, 60].map((lead_min, i) => ({ lead_min, p_rain: 0.9, p_post: p[i] }));
		const example = perLead([0.1, 0.3, 0.6, 0.8, 0.8]);
		// A sidecar that serves the model but predates `arrival_min`.
		stubFetch(() => json({ ...BODY, per_lead: example }));
		expect((await fetchPointForecast(55.6761, 12.5683))!.arrivalMin).toBeCloseTo(23.333, 3);
		stubFetch(() => json({ ...BODY, per_lead: example, arrival_min: 23.333333333333332 }));
		expect((await fetchPointForecast(55.6761, 12.5683))!.arrivalMin).toBeCloseTo(23.333, 3);
		// An older model without a 10-minute lead: the ETA stays.
		stubFetch(() => json({ ...BODY, per_lead: perLead([null, 0.3, 0.6, 0.8, 0.8]) }));
		const older = (await fetchPointForecast(55.6761, 12.5683))!;
		expect(older.arrivalMin).toBeNull();
		expect(older.etaMin).toBe(16);
	});

	it('keeps a measured zero, which is dry rather than unknown', async () => {
		stubFetch(() => json({ ...BODY, observed_mm_h: 0 }));
		expect((await fetchPointForecast(55.6761, 12.5683))!.observedMmH).toBe(0);
	});

	it('reads a missing or null rain field as an empty series, not as dry', async () => {
		// A sidecar older than the product omits the key entirely.
		const { forecast_mm_h: _omitted, ...older } = BODY;
		stubFetch(() => json(older));
		expect((await fetchPointForecast(55.6761, 12.5683))!.rainSeries).toEqual([]);
		// A cycle that produced none sends an explicit null.
		stubFetch(() => json({ ...BODY, forecast_mm_h: null }));
		expect((await fetchPointForecast(55.6761, 12.5683))!.rainSeries).toEqual([]);
		// Empty is empty; the headline falls back to the ensemble ETA there.
		stubFetch(() => json({ ...BODY, forecast_mm_h: [] }));
		expect((await fetchPointForecast(55.6761, 12.5683))!.rainSeries).toEqual([]);
	});

	it('sorts the rain field by lead and drops entries with no instant', async () => {
		// The client-side path drops unstamped entries too: a step we cannot
		// place on the clock is worse than one fewer sample.
		stubFetch(() =>
			json({
				...BODY,
				forecast_mm_h: [
					{ lead_min: 20, valid_ts_utc: '2026-08-28T12:21:30+00:00', mm_h: 1 },
					{ lead_min: 10, valid_ts_utc: '', mm_h: 5 },
					{ lead_min: 0, valid_ts_utc: '2026-08-28T12:01:30+00:00', mm_h: 3 }
				]
			})
		);
		const forecast = await fetchPointForecast(55.6761, 12.5683);
		expect(forecast!.rainSeries.map((s) => s.leadMin)).toEqual([0, 20]);
	});

	it('asks the endpoint for the point it was given', async () => {
		let seen = '';
		stubFetch((url) => {
			seen = url;
			return json(BODY);
		});
		await fetchPointForecast(55.6761, 12.5683);
		expect(seen).toBe('/forecast?lat=55.6761&lon=12.5683');
	});

	it('maps the endpoint’s off-coverage and cold-start answers', async () => {
		stubFetch(() => json({ detail: 'outside the grid' }, 400));
		expect(await fetchPointForecast(0, 0)).toBeNull();
		stubFetch(() => json({ detail: 'no cycle yet' }, 503));
		await expect(fetchPointForecast(55.6, 12.5)).rejects.toBeInstanceOf(NoDataError);
		stubFetch(() => json({ detail: 'boom' }, 500));
		await expect(fetchPointForecast(55.6, 12.5)).rejects.toThrow(/HTTP 500/);
	});
});

/**
 * The merge the point store performs on every selection.
 *
 * The grids answer instantly and answer almost everything; the one thing they
 * cannot carry is the gauge-trained probability the site serves, because
 * computing it needs the cycle's flow field and its raw ensemble fractions
 * and neither is published. So `/forecast` is fetched for every point and
 * only its probabilities are folded in — the sampled series, ETA and motion
 * are the client's and must survive untouched.
 */
describe('withServedProbabilities', () => {
	const client = {
		lat: 55.6,
		lon: 12.5,
		radarTsUtc: '2026-08-28T12:00:00+00:00',
		perLead: [
			{ leadMin: 10, pRain: 0.9, pPost: null },
			{ leadMin: 20, pRain: 0.95, pPost: null }
		],
		etaMin: 14,
		intensityMmH: 2.1,
		observedMmH: 0.4,
		rainSeries: [{ leadMin: 0, validTsUtc: '2026-08-28T12:00:00+00:00', mmH: 1.1 }],
		motion: { speedKmh: 31, bearingFromDeg: 250, compass: 'w' as const },
		confidence: null,
		calibrated: false,
		probabilitySource: null,
		source: 'client' as const
	};

	const server = {
		...client,
		perLead: [
			{ leadMin: 10, pRain: 0.62, pPost: 0.41 },
			{ leadMin: 20, pRain: 0.71, pPost: 0.55 }
		],
		rainSeries: [],
		motion: null,
		confidence: 0.72,
		calibrated: true,
		probabilitySource: 'postprocess' as const,
		source: 'server' as const
	};

	it('takes the probabilities and leaves everything else alone', () => {
		const merged = withServedProbabilities(client, server);
		expect(merged.perLead).toEqual([
			{ leadMin: 10, pRain: 0.62, pPost: 0.41 },
			{ leadMin: 20, pRain: 0.71, pPost: 0.55 }
		]);
		expect(merged.probabilitySource).toBe('postprocess');
		expect(merged.confidence).toBe(0.72);
		expect(merged.calibrated).toBe(true);
		// The client's own answers: the endpoint serves no motion and no
		// series, and blanking them would cost the headline and the arrow.
		expect(merged.rainSeries).toBe(client.rainSeries);
		expect(merged.motion).toBe(client.motion);
		expect(merged.etaMin).toBe(14);
		expect(merged.source).toBe('client');
	});

	it('takes the arrival with the stamp it counts from, not the client’s', () => {
		const merged = withServedProbabilities(
			{ ...client, generatedAtUtc: '2026-08-28T12:01:30+00:00' },
			{ ...server, arrivalMin: 9, arrivalFromUtc: '2026-08-28T12:06:30+00:00' }
		);
		expect(merged.arrivalMin).toBe(9);
		expect(merged.arrivalFromUtc).toBe('2026-08-28T12:06:30+00:00');
		expect(merged.generatedAtUtc).toBe('2026-08-28T12:01:30+00:00');
		// An answer without one leaves the panel on the ETA.
		expect(withServedProbabilities(client, server).arrivalMin).toBeNull();
	});

	it('matches leads by value, never by position', () => {
		const partial = { ...server, perLead: [{ leadMin: 20, pRain: 0.71, pPost: 0.55 }] };
		const merged = withServedProbabilities(client, partial);
		// Lead 10 is absent from the server's answer: it keeps the sampled
		// value rather than taking lead 20's.
		expect(merged.perLead[0]).toEqual({ leadMin: 10, pRain: 0.9, pPost: null });
		expect(merged.perLead[1]).toEqual({ leadMin: 20, pRain: 0.71, pPost: 0.55 });
	});

	it('reads a server without a source as the curve', () => {
		const older = { ...server, probabilitySource: null };
		expect(withServedProbabilities(client, older).probabilitySource).toBe('curve');
	});

	it('takes over what the served model was fitted against, gauges when unsaid', () => {
		const radar = { ...server, servedTruth: 'radar' as const };
		expect(withServedProbabilities(client, radar).servedTruth).toBe('radar');
		expect(withServedProbabilities(client, server).servedTruth).toBe('gauge');
	});
});
