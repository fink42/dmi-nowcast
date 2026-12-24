<script lang="ts">
	/**
	 * "How good are we?" — the page that has to be readable by someone who
	 * does not know what a Brier score is, and checkable by someone who does.
	 *
	 * Three rules run through it:
	 *
	 *  - **The page follows the report's `truth`.** `gauge` is the page
	 *    described here. With `radar` the radar is the only truth, every text
	 *    comes from the catalog's `radarTruth` wording, what "rain" and
	 *    "right" mean is said once under the methods, and the gauges have one
	 *    line under the cards.
	 *  - **Two truths, always labelled** (`gauge`). The radar sees the whole country but
	 *    is blind to its own biases; the gauges are the ground but are a
	 *    hundred points on a 10-minute clock. Every number says which one it
	 *    was measured against.
	 *  - **Missing is missing.** Every section of `quality.json` may be null,
	 *    and a null renders as "not measured yet" — never as a zero, and never
	 *    as an empty chart that looks like a measurement of nothing.
	 *  - **Plain language first, detail after.** Three sentences at the top,
	 *    the diagrams below them, and the rules and their limits at the
	 *    bottom, where the reader who got that far wants them.
	 */
	import { onMount } from 'svelte';
	import { forTruth, locale, t } from '$lib/i18n';
	import { DMI_OPEN_DATA_URL } from '$lib/links';
	import SiteFooter from '$lib/components/SiteFooter.svelte';
	import QualityDiagram from '$lib/components/QualityDiagram.svelte';
	import QualityStationMap from '$lib/components/QualityStationMap.svelte';
	import { localDate } from '$lib/quality/dates';
	import { eventRows } from '$lib/quality/events';
	import { fetchQuality } from '$lib/quality/load';
	import {
		countText,
		decimalText,
		freshnessLine,
		gaugeCheckLine,
		marginCard,
		rainingNowLines,
		reliabilityCard,
		warningsCard
	} from '$lib/quality/sentences';
	import { thresholdIntro, thresholdRows } from '$lib/quality/thresholds';
	import type { QualityReport } from '$lib/quality/schema';

	let status = $state<'loading' | 'ready' | 'error'>('loading');
	let report = $state<QualityReport | null>(null);

	onMount(() => {
		const abort = new AbortController();
		fetchQuality(abort.signal)
			.then((parsed) => {
				report = parsed;
				status = 'ready';
			})
			.catch((error: unknown) => {
				if (abort.signal.aborted) return;
				// One line on screen and the detail on the console: a page about
				// honesty must not invent numbers when it cannot read any.
				console.warn('quality.json', error);
				status = 'error';
			});
		return () => abort.abort();
	});

	const radarOnly = $derived(report?.truth === 'radar');
	/** The catalog in the wording of the report's truth. */
	const c = $derived(forTruth(t(), report?.truth ?? 'gauge'));

	const cards = $derived(
		report
			? [
					{
						title: c.quality.headline.reliabilityTitle,
						card: reliabilityCard(c, locale(), report.headline.reliability)
					},
					{
						title: c.quality.headline.warningsTitle,
						card: warningsCard(c, locale(), report.headline.warnings)
					},
					{
						title: c.quality.headline.marginTitle,
						card: marginCard(c, locale(), report.headline.persistence_margin)
					}
				]
			: []
	);

	const rainingNow = $derived(report ? rainingNowLines(c, locale(), report.raining_now) : null);
	const rows = $derived(report ? eventRows(c, locale(), report.events) : []);
	const methods = $derived(report?.methods ?? null);
	const windows = $derived(report?.windows ?? null);
	const thresholds = $derived(report?.thresholds ?? null);
	const gaugeLine = $derived(report ? gaugeCheckLine(c, locale(), report.gauge_check) : null);
	const thresholdTable = $derived(report ? thresholdRows(c, locale(), thresholds) : []);
</script>

<article class="prose">
	<h1>{c.quality.title}</h1>
	<!-- Which wording is right is not known until the report is here. -->
	{#if status !== 'loading'}
		<p class="lead">{c.quality.lead}</p>
	{/if}

	{#if status === 'loading'}
		<p class="quiet">{c.quality.loading}</p>
	{:else if status === 'error' || !report}
		<p class="quiet">{c.quality.error}</p>
	{:else}
		<section class="cards">
			{#each cards as entry (entry.title)}
				<div class="card" class:unmeasured={!entry.card.measured}>
					<h2>{entry.title}</h2>
					<p class="sentence">
						{#each entry.card.segments as segment, i (i)}
							{#if segment.strong}<strong>{segment.text}</strong>{:else}{segment.text}{/if}
						{/each}
					</p>
					{#if entry.card.detail}
						<p class="detail">{entry.card.detail}</p>
					{/if}
				</div>
			{/each}
			{#if gaugeLine}<p class="detail">{gaugeLine}</p>{/if}
		</section>

		<h2>{c.quality.reliability.title}</h2>
		{#if report.reliability.radar || report.reliability.gauge}
			<QualityDiagram reliability={report.reliability} truth={report.truth} />
		{:else}
			<p class="quiet">{c.quality.reliability.none}</p>
		{/if}

		<h2>{c.quality.stations.title}</h2>
		{#if report.stations}
			<QualityStationMap
				stations={report.stations}
				reference={report.headline.warnings?.pod ?? null}
				truth={report.truth}
			/>
		{:else}
			<p class="quiet">{c.quality.stations.none}</p>
		{/if}

		<h2>{c.quality.rainingNow.title}</h2>
		{#if rainingNow}
			<p>{rainingNow.sentence}</p>
			<p>{rainingNow.comparison}</p>
			<p class="detail">{rainingNow.detail}</p>
		{:else}
			<p class="quiet">{c.quality.rainingNow.none}</p>
		{/if}

		<h2>{c.quality.events.title}</h2>
		{#if rows.length > 0}
			<p>{c.quality.events.intro}</p>
			<div class="scroll">
				<table class="events">
					<thead>
						<tr>
							<th scope="col">{c.quality.events.colStation}</th>
							<th scope="col">{c.quality.events.colWarned}</th>
							<th scope="col">{c.quality.events.colSaid}</th>
							<th scope="col">{c.quality.events.colHappened}</th>
							<th scope="col">{c.quality.events.colError}</th>
						</tr>
					</thead>
					<tbody>
						{#each rows as row (row.key)}
							<tr class:miss={!row.hit}>
								<th scope="row">{row.name}</th>
								<td>{row.warnedAt}</td>
								<td>{row.said}</td>
								<td>{row.happened}</td>
								<td>{row.error ?? c.quality.events.empty}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		{:else}
			<p class="quiet">{c.quality.events.none}</p>
		{/if}

		<h2>{c.quality.thresholds.title}</h2>
		{#if thresholdTable.length > 0}
			<p>{thresholdIntro(c, thresholds)}</p>
			<div class="scroll">
				<table class="thresholds">
					<thead>
						<tr>
							<th scope="col">{c.quality.thresholds.colHorizon}</th>
							<th scope="col">{c.quality.thresholds.colThreshold}</th>
							<th scope="col">{c.quality.thresholds.colPrecision}</th>
							<th scope="col">{c.quality.thresholds.colRecall}</th>
							{#if !radarOnly}<th scope="col">{c.quality.thresholds.colF1}</th>{/if}
							<th scope="col">{c.quality.thresholds.colWarnings}</th>
						</tr>
					</thead>
					<tbody>
						{#each thresholdTable as row (row.key)}
							<tr class:unfitted={row.insufficient}>
								<th scope="row">{row.horizon}</th>
								<td>{row.threshold}</td>
								<td>{row.precision}</td>
								<td>{row.recall}</td>
								{#if !radarOnly}<td>{row.f1}</td>{/if}
								<td>{row.warnings}</td>
							</tr>
							{#if row.note}
								<tr class="note">
									<td colspan={radarOnly ? 5 : 6}>{row.note}</td>
								</tr>
							{/if}
						{/each}
					</tbody>
				</table>
			</div>
			<p class="detail">
				{c.quality.thresholds.fallbackNote(thresholds!.fallback_threshold_pct)}
				{#if thresholds?.fitted_at_utc}
					{c.quality.thresholds.fittedAt(localDate(thresholds.fitted_at_utc, locale()))}
				{/if}
			</p>
		{:else}
			<p class="quiet">{c.quality.thresholds.none}</p>
		{/if}

		<h2>{c.quality.methods.title}</h2>
		{#if radarOnly && methods?.radar_rule}
			{@const rule = methods.radar_rule}
			{@const lead = methods.subscriber_rule.lead_min}
			<h3>{c.quality.definitions.title}</h3>
			<ul>
				<li>
					{c.quality.definitions.rain(
						decimalText(rule.wet_mm_h, locale(), 1),
						countText(rule.radius_km, locale())
					)}
				</li>
				<li>{c.quality.definitions.start(rule.dry_min)}</li>
				<li>{c.quality.definitions.right(lead, rule.tolerance_min, rule.frame_min)}</li>
				<li>{c.quality.definitions.caught(lead, rule.tolerance_min)}</li>
				<li>{c.quality.definitions.missing}</li>
			</ul>
		{/if}
		<h3>{c.quality.methods.radarTitle}</h3>
		<p>{c.quality.methods.radarBody}</p>
		{#if !radarOnly}
			<h3>{c.quality.methods.gaugeTitle}</h3>
			<p>{c.quality.methods.gaugeBody}</p>
		{/if}

		{#if methods}
			<h3>{c.quality.methods.rulesTitle}</h3>
			<dl>
				{#if !radarOnly}
					<dt>{c.quality.methods.wetRule}</dt>
					<dd>{methods.gauge_wet_rule}</dd>
					<dt>{c.quality.methods.onsetRule}</dt>
					<dd>{methods.onset_rule}</dd>
					<dt>{c.quality.methods.threshold}</dt>
					<dd>{c.quality.methods.thresholdValue(decimalText(methods.threshold_mm_h, locale(), 1))}</dd>
				{/if}
				<dt>{c.quality.methods.frameAge}</dt>
				<dd>
					{c.quality.methods.frameAgeValue(
						countText(methods.frame_age_range_min[0], locale()),
						countText(methods.frame_age_range_min[1], locale())
					)}
				</dd>
				<dt>{c.quality.methods.subscriberRule}</dt>
				<dd>
					{#if methods.subscriber_rule.onset_threshold_pct !== undefined}
						{c.quality.methods.subscriberRuleOnsetValue(
							c.quality.percent(methods.subscriber_rule.onset_threshold_pct),
							(methods.subscriber_rule.post_threshold_pct ?? 0) > 0
								? c.quality.percent(methods.subscriber_rule.post_threshold_pct ?? 0)
								: null,
							methods.subscriber_rule.lead_min,
							methods.subscriber_rule.persistence_obs,
							methods.subscriber_rule.rearm_after_min
						)}
					{:else}
						{c.quality.methods.subscriberRuleValue(
							c.quality.percent(methods.subscriber_rule.threshold_pct),
							methods.subscriber_rule.lead_min,
							methods.subscriber_rule.persistence_obs,
							methods.subscriber_rule.rearm_after_min
						)}
					{/if}
				</dd>
				<dt>{c.quality.methods.sourceRadar}</dt>
				<dd>{methods.sources.radar}</dd>
				{#if !radarOnly}
					<dt>{c.quality.methods.sourceGauges}</dt>
					<dd>{methods.sources.gauges}</dd>
				{/if}
			</dl>
		{/if}
		<p class="detail">{c.quality.methods.leadErrorNote}</p>

		{#if windows && (windows.radar || windows.gauge || windows.live)}
			<h3>{c.quality.methods.windowsTitle}</h3>
			<ul>
				{#if windows.radar}
					<li>
						{c.quality.methods.radarWindow(
							localDate(windows.radar.from, locale()),
							localDate(windows.radar.to, locale()),
							countText(windows.radar.events, locale()),
							countText(windows.radar.points, locale())
						)}
					</li>
				{/if}
				{#if windows.gauge}
					<li>
						{c.quality.methods.gaugeWindow(
							localDate(windows.gauge.from, locale()),
							localDate(windows.gauge.to, locale()),
							countText(windows.gauge.events, locale()),
							countText(windows.gauge.stations, locale())
						)}
					</li>
				{/if}
				{#if windows.live}
					<li>
						{c.quality.methods.liveWindow(
							windows.live.days,
							localDate(windows.live.from, locale()),
							localDate(windows.live.to, locale())
						)}
					</li>
				{/if}
			</ul>
		{/if}

		<p>
			{c.quality.methods.cadence}
			{freshnessLine(c, locale(), report)}
		</p>
		<p>
			{c.quality.methods.attribution}
			<a href={DMI_OPEN_DATA_URL} target="_blank" rel="noreferrer">{t().data.radarLink}</a>
		</p>
	{/if}
</article>
<SiteFooter />

<style>
	.quiet {
		color: var(--muted);
	}

	.cards {
		display: grid;
		gap: 0.7rem;
		margin: 1rem 0 1.6rem;
	}

	.card {
		background: var(--surface);
		border: 1px solid var(--border);
		border-radius: var(--radius);
		padding: 0.75rem 0.9rem;
	}

	.card h2 {
		font-size: 0.78rem;
		text-transform: uppercase;
		letter-spacing: 0.03em;
		color: var(--muted);
		margin: 0 0 0.3rem;
	}

	.sentence {
		margin: 0;
		font-size: 1rem;
	}

	.sentence strong {
		font-size: 1.15rem;
	}

	.card.unmeasured .sentence {
		color: var(--muted);
	}

	.detail {
		margin: 0.3rem 0 0;
		font-size: 0.78rem;
		color: var(--muted);
	}

	dl {
		margin: 0.4rem 0 0.8rem;
		font-size: 0.9rem;
	}

	dt {
		font-weight: 600;
		margin-top: 0.5rem;
	}

	dd {
		margin: 0.1rem 0 0;
		color: var(--muted);
	}

	.scroll {
		overflow-x: auto;
	}

	table.events,
	table.thresholds {
		border-collapse: collapse;
		font-size: 0.82rem;
		width: 100%;
	}

	table.events th,
	table.events td,
	table.thresholds th,
	table.thresholds td {
		text-align: left;
		padding: 0.3rem 0.55rem 0.3rem 0;
		border-bottom: 1px solid var(--border);
		white-space: nowrap;
	}

	table.events thead th,
	table.thresholds thead th {
		color: var(--muted);
		font-weight: 500;
	}

	table.events tbody th,
	table.thresholds tbody th {
		font-weight: 600;
	}

	/* A horizon the fit cannot speak for keeps its row and loses its weight. */
	table.thresholds tr.unfitted td,
	table.thresholds tr.unfitted th {
		color: var(--muted);
	}

	table.thresholds tr.note td {
		color: var(--muted);
		font-size: 0.76rem;
		white-space: normal;
		padding-bottom: 0.45rem;
	}

	/* A false alarm is not a failure to hide; it is greyed, not deleted. */
	table.events tr.miss td,
	table.events tr.miss th {
		color: var(--muted);
	}
</style>
