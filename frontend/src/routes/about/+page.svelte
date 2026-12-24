<script lang="ts">
	import { base } from '$app/paths';
	import { onMount } from 'svelte';
	import { forTruth, t, type Truth } from '$lib/i18n';
	import { GITHUB_URL } from '$lib/links';
	import SiteFooter from '$lib/components/SiteFooter.svelte';
	import { fetchQuality } from '$lib/quality/load';

	/**
	 * What the site's numbers are held against, read off the quality report;
	 * `gauge` until it says otherwise, as everywhere else.
	 */
	let truth = $state<Truth>('gauge');
	const c = $derived(forTruth(t(), truth));

	onMount(() => {
		const abort = new AbortController();
		fetchQuality(abort.signal)
			.then((report) => (truth = report.truth))
			.catch((error: unknown) => {
				if (!abort.signal.aborted) console.warn('quality.json', error);
			});
		return () => abort.abort();
	});
</script>

<article class="prose">
	<h1>{t().about.title}</h1>
	<p class="lead">{t().about.lead}</p>

	<h2>{t().about.honestyTitle}</h2>
	<p>{t().about.honesty}</p>

	<h2>{t().about.howTitle}</h2>
	<ol>
		{#each c.about.how as sentence, i (i)}
			<li>{sentence}</li>
		{/each}
	</ol>

	<h2>{t().about.qualityTitle}</h2>
	<p>
		{c.about.qualityBody}
		<a href={`${base}/quality/`}>{t().about.qualityLink}</a>
	</p>

	<h2>{t().about.limitsTitle}</h2>
	<ul>
		{#each c.about.limits as limit, i (i)}
			<li>{limit}</li>
		{/each}
	</ul>

	<h2>{t().about.sourceTitle}</h2>
	<p>
		{t().about.sourceBody}
		<a href={GITHUB_URL} target="_blank" rel="noreferrer">{t().about.sourceLink}</a>
	</p>
</article>
<SiteFooter />
