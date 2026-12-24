/**
 * Danish catalog — the reference locale. Its shape is the `Catalog` type every
 * other locale must satisfy (see ./types.ts), so adding a string here makes
 * the compiler demand a translation everywhere else.
 *
 * Strings that need values are functions; everything else is a plain string.
 * Nothing user-visible may be written outside this file and its siblings.
 */
export const da = {
	locale: 'da',
	htmlLang: 'da',
	site: {
		title: 'Regnradar',
		tagline: 'Kortsigtet regnvarsel for Danmark',
		description:
			'Hvornår kommer regnen? Kortsigtet nowcast for hele Danmark, beregnet ud fra DMI’s radar.',
		skipToMap: 'Gå til kortet'
	},
	nav: {
		map: 'Kort',
		about: 'Om',
		quality: 'Kvalitet',
		data: 'Data',
		privacy: 'Privatliv',
		support: 'Støt',
		menu: 'Menu',
		close: 'Luk'
	},
	lang: {
		toggle: 'Sprog',
		da: 'Dansk',
		en: 'English',
		switchToEn: 'Skift til engelsk',
		switchToDa: 'Skift til dansk'
	},
	map: {
		label: 'Kort over Danmark med regnradar',
		attributionRadar: 'Radardata: DMI',
		locate: 'Brug min placering',
		locating: 'Finder din placering …',
		locateDenied: 'Placering ikke tilladt. Tryk et sted på kortet i stedet.',
		locateFailed: 'Kunne ikke finde din placering. Tryk et sted på kortet i stedet.',
		locateOutside: 'Din placering ligger uden for radarens dækning af Danmark.',
		hint: 'Tryk et sted på kortet for at få en prognose',
		zoomIn: 'Zoom ind',
		zoomOut: 'Zoom ud',
		selectedPoint: 'Valgt punkt'
	},
	loop: {
		play: 'Afspil',
		pause: 'Pause',
		/**
		 * To mærker på samme spor, og de er ikke samme tidspunkt: `latest` er det
		 * nyeste radarbillede (14–24 min gammelt, når nogen kigger), og `now` er
		 * beskuerens eget ur ude blandt prognosebillederne.
		 */
		now: 'Nu',
		latest: 'Seneste',
		lead: (min: number) => `+${min} min`,
		lag: (min: number) => `−${min} min`,
		frameOf: (i: number, n: number) => `Billede ${i} af ${n}`,
		scrubber: 'Tidslinje',
		stateObserved: 'observeret',
		stateNow: 'seneste observation',
		stateForecast: 'prognose',
		buffering: 'henter billede …',
		radarAge: (min: number) =>
			min < 1 ? 'Radardata: under 1 min gamle' : `Radardata: ${min} min gamle`,
		pipelineStale: 'Beregningen er sat i stå — prognosen bliver ikke opdateret lige nu',
		radarOld: 'Radarbilledet er ældre end normalt — der er endnu ikke kommet et nyere fra DMI',
		noFrames: 'Ingen radarbilleder tilgængelige lige nu'
	},
	panel: {
		title: 'Prognose for punktet',
		close: 'Luk prognose',
		collapse: 'Minimér prognose',
		expand: 'Vis prognose',
		loading: 'Henter prognose …',
		headlineRainingNow: 'Det regner her nu',
		headlineEta: (min: number, at?: string | null) =>
			at ? `Regn om ca. ${min} min (kl. ${at})` : `Regn om ca. ${min} min`,
		headlineNoRain: 'Ingen regn forventet den næste time',
		headlineUnknown: 'Ingen prognose for dette punkt',
		etaLabel: 'Forventet ankomst',
		etaValue: (min: number, at?: string | null) =>
			at ? `om ca. ${min} min, kl. ${at}` : `om ca. ${min} min`,
		etaNow: 'nu',
		etaNone: 'ingen regn inden for horisonten',
		intensityLabel: 'Intensitet',
		intensityValue: (mmH: number) => `${mmH.toFixed(1)} mm/t`,
		intensityNone: 'ingen',
		intensityLight: 'let',
		intensityModerate: 'moderat',
		intensityHeavy: 'kraftig',
		intensityViolent: 'voldsom',
		motionLabel: 'Cellebevægelse',
		motionValue: (from: string, kmh: number) => `Kommer fra ${from} · ${kmh} km/t`,
		motionNone: 'Ingen målt cellebevægelse her',
		compass: {
			n: 'N',
			ne: 'NØ',
			e: 'Ø',
			se: 'SØ',
			s: 'S',
			sw: 'SV',
			w: 'V',
			nw: 'NV'
		},
		probabilityLabel: 'Sandsynlighed for regn',
		probabilityValue: (pct: number) => `${pct} %`,
		probabilityWithin: (min: number, pct: number) =>
			`Sandsynlighed for regn inden for ${min} min: ${pct} %`,
		gaugeCalibratedNote:
			'Sandsynlighederne er kalibreret mod DMI’s regnmålere — det, der faktisk blev målt på jorden, ikke det, radaren så.',
		confidenceLabel: 'Sikkerhed',
		confidenceValue: (pct: number) => `${pct} %`,
		confidenceHigh: 'høj',
		confidenceMedium: 'middel',
		confidenceLow: 'lav',
		radarAgeLabel: 'Radardata',
		radarAgeValue: (min: number) => (min < 1 ? 'under 1 min gamle' : `${min} min gamle`),
		calibratedBadge: 'Kalibreret',
		calibratedTooltip:
			'Sandsynlighederne er isotonisk kalibreret mod et backtest-korpus fra DMI’s arkiv.',
		uncalibratedBadge: 'Ukalibreret',
		uncalibratedTooltip:
			'Denne cyklus serverer rå sandsynligheder — de er ikke justeret mod backtest-data.',
		calibratedMore: 'Se hvor gode vi er.',
		offCoverage: 'Uden for radarens dækning',
		offCoverageBody:
			'Punktet ligger uden for det radarbillede, prognosen bygger på. Der står ikke 0 % — vi ved det simpelthen ikke.',
		coordinates: (lat: number, lon: number) => `${lat.toFixed(3)}° N, ${lon.toFixed(3)}° Ø`,
		sourceLocal: 'Beregnet i browseren',
		sourceServer: 'Hentet fra serveren',
		error: 'Prognosen kunne ikke hentes. Prøv igen om lidt.',
		leadAxis: 'Minutter frem'
	},
	/**
	 * Notifications. `fallbackTitle` / `fallbackBody` are read by the service
	 * worker for a push message it cannot parse — the only strings in the
	 * catalog that are rendered outside the app.
	 */
	push: {
		title: 'Besked når regnen nærmer sig',
		enable: 'Giv besked her',
		working: 'Arbejder …',
		showSettings: 'Indstillinger',
		hideSettings: 'Skjul indstillinger',
		/**
		 * Ét valg, i almindelige ord: hvor lang tid i forvejen. Tærsklen er
		 * ikke en indstilling — den er tilpasset pr. horisont og vises som
		 * en oplysning under vælgeren.
		 */
		leadLabel: 'Varsl mig så mange minutter i forvejen',
		leadOption: (min: number) => `${min} min`,
		factTable: (pct: number, date: string) =>
			`Varsler i dag ved ${pct} % — tilpasset efter DMI’s regnmålere ${date}.`,
		factTableUndated: (pct: number) =>
			`Varsler i dag ved ${pct} % — tilpasset efter DMI’s regnmålere.`,
		factFallback: (pct: number) =>
			`Varsler i dag ved ${pct} % (standard, indtil der er data nok).`,
		/** En horisont på startreglen: regnen BEGYNDER, evt. OG regn i det hele taget (S11). */
		factOnset: (onsetPct: number, postPct: number, date: string | null) =>
			`Varsler i dag, når sandsynligheden for, at regnen begynder, er mindst ${onsetPct} %${postPct > 0 ? ` og sandsynligheden for regn er mindst ${postPct} %` : ''} — tilpasset efter DMI’s regnmålere${date ? ` ${date}` : ''}.`,
		factOverride: (pct: number) =>
			`Tilsidesat: ${pct} % — bruges i stedet for den tilpassede værdi.`,
		leadAdjusted: (stored: number, shown: number) =>
			`Dine beskeder var sat til ${stored} min, som ikke længere tilbydes — ${shown} min er valgt i stedet.`,
		quietLabel: 'Ingen beskeder om natten',
		quietFrom: 'Fra',
		quietTo: 'Til',
		save: 'Gem',
		cancel: 'Fortryd',
		edit: 'Ændr',
		moveHere: 'Flyt hertil',
		stop: 'Stop besked',
		summary: (coordinates: string, leadMin: number, thresholdPct: number) =>
			`Du får besked ved ${coordinates}, når sandsynligheden for regn inden for ${leadMin} min er over ${thresholdPct} %.`,
		summaryOnset: (coordinates: string, leadMin: number, onsetPct: number, postPct: number) =>
			`Du får besked ved ${coordinates}, når sandsynligheden for, at regnen begynder inden for ${leadMin} min, er mindst ${onsetPct} %${postPct > 0 ? ` og sandsynligheden for regn er mindst ${postPct} %` : ''}.`,
		summaryQuiet: (start: string, end: string) =>
			`Du får ingen beskeder mellem ${start} og ${end}.`,
		summaryWithdraw:
			'Ser regnen alligevel ikke ud til at komme, trækkes beskeden stille tilbage — uden ny lyd.',
		movedAway: 'Beskeden er sat ved et andet punkt end det, du kigger på nu.',
		iosNotInstalled:
			'På iPhone og iPad skal siden lægges på hjemmeskærmen, før den må sende beskeder: tryk Del, vælg “Føj til hjemmeskærm”, og åbn siden derfra.',
		unsupported: 'Din browser kan ikke sende beskeder om regn.',
		insecure: 'Beskeder kræver en sikker forbindelse (https).',
		denied:
			'Beskeder er blokeret for denne side. Du kan tillade dem igen i browserens indstillinger.',
		capacity: 'Der er ikke plads til flere enheder lige nu. Prøv igen senere.',
		retry: 'Prøv igen',
		retryAfter: (min: number) =>
			min <= 1 ? 'Du kan prøve igen om et minut.' : `Du kan prøve igen om ${min} minutter.`,
		fallbackTitle: 'Regnradar',
		fallbackBody: 'Ny besked',
		errors: {
			permission: 'Du gav ikke browseren lov til at vise beskeder.',
			offCoverage: 'Punktet ligger uden for radarens dækning — derfra kan der ikke sendes besked.',
			unavailable: 'Serveren sender ingen beskeder lige nu.',
			invalid:
				'Serveren kunne ikke bruge browserens beskedabonnement. Prøv igen — eller i en anden browser, hvis det bliver ved.',
			tooLarge: 'Serveren afviste forespørgslen, fordi den var for stor. Prøv igen om lidt.',
			rateLimited: 'For mange forsøg på kort tid. Vent lidt, og prøv så igen.',
			failed: 'Beskeden kunne ikke slås til. Prøv igen om lidt.'
		}
	},
	status: {
		loading: 'Henter data …',
		offline: 'Ingen forbindelse til tjenesten',
		offlineCached: 'Ingen forbindelse til tjenesten — viser de sidst hentede data',
		noData: 'Tjenesten har endnu ingen data. Første cyklus tager et par minutter.',
		retry: 'Prøv igen',
		updated: (time: string) => `Opdateret kl. ${time}`
	},
	footer: {
		disclaimer: 'Ikke en officiel varslingstjeneste',
		official: 'Officielle varsler kommer fra DMI.',
		attribution: 'Radardata: DMI',
		source: 'Kildekode på GitHub'
	},
	about: {
		title: 'Om',
		lead: 'Et hobbyprojekt, der prøver at svare på ét spørgsmål: hvornår begynder det at regne her?',
		honestyTitle: 'Hvad det her er',
		honesty:
			'Det er et hobbyprojekt, bygget om aftenen med kraftig AI-hjælp — vibe-kodet, fordi det er den tid, der er. Det kører på én lille server, uden SLA og uden løfter om, at noget virker i morgen. Algoritmen og valideringen er til gengæld ægte.',
		howTitle: 'Sådan virker det',
		how: [
			'Hvert femte minut henter tjenesten DMI’s nationale radarkomposit for hele Danmark.',
			'To på hinanden følgende billeder giver et bevægelsesfelt — tæt optisk flow, der viser hvor byger er på vej hen.',
			'Regnfeltet flyttes derefter fremad langs bevægelsen, minut for minut, op til en time.',
			'Et STEPS-ensemble gentager det 24 gange med tilfældig støj på de små skalaer, som mister forudsigelighed først, og andelen af medlemmer med regn bliver til en sandsynlighed.',
			'Sandsynligheden korrigeres til sidst efter det, DMI’s regnmålere har målt på jorden, så “70 %” gerne skulle betyde 70 %.'
		],
		limitsTitle: 'Grænserne',
		limits: [
			'Radaren måler den kraftigste ekko i søjlen over jorden — ikke regn på jorden. Intensiteten er derfor et overkantsskøn, ikke en regnmåler.',
			'Fremskrivning af regn mister hurtigt sin skarphed: 0–30 minutter er nyttigt, op mod 60 minutter er svagt, og længere ude vinder en vejrmodel klart.',
			'Sommerens byger er omkring tre gange sværere end vinterens jævne regn.'
		],
		qualityTitle: 'Hvor gode er vi?',
		qualityBody:
			'Løftet om, at “70 %” skal være 70 % værd, er til at efterprøve — og det er prøvet efter mod både radaren og DMI’s regnmålere.',
		qualityLink: 'Se tallene',
		sourceTitle: 'Kildekode',
		sourceBody: 'Alt — algoritme, tjeneste og denne side — ligger frit tilgængeligt på GitHub.',
		sourceLink: 'github.com/nsimonsen/dmi-nowcast'
	},
	/**
	 * Kvalitetssiden. To sandheder ser hver sin ting — radaren, som dækker
	 * hele landet, og regnmålerne, som måler det man mærker — og hvert tal
	 * her siger hvilken af dem det er målt mod. Manglende måling har sin egen
	 * sætning (`notMeasured`): et nul og “ikke målt endnu” ser ens ud som tal
	 * og betyder det modsatte.
	 */
	quality: {
		title: 'Hvor gode er vi?',
		description:
			'Hvor gode prognosen og regnvarslerne er, målt på det, der skete bagefter.',
		lead: 'Tallene her er målt mod to sandheder, der ser hver sin ting: radaren, som dækker hele landet, og DMI’s regnmålere, som måler det, man mærker.',
		loading: 'Henter tallene …',
		error: 'Tallene kunne ikke hentes. Prøv igen om lidt.',
		notMeasured: 'Ikke målt endnu.',
		/** Kun når radaren er sandheden: den ene linje, regnmålerne har på siden. */
		gaugeCheck: (confirmed: string, total: string, share: string) =>
			`Regnmålere på jorden bekræftede ${confirmed} af ${total} varsler (${share}).`,
		/**
		 * Hvad “regn” og “rigtigt” betyder, når radaren er sandheden. Det ene
		 * sted, det står; tallene kommer fra rapporten.
		 */
		definitions: {
			title: 'Hvad er regn, og hvad er et rigtigt varsel?',
			rain: (mmH: string, km: string) =>
				`Det regner, når radaren viser mindst ${mmH} mm regn i timen inden for ${km} km af stedet.`,
			start: (dryMin: number) =>
				`Regnen begynder, når radaren viser regn efter mindst ${dryMin} minutter uden.`,
			right: (leadMin: number, extraMin: number, frameMin: number) =>
				`Et varsel er rigtigt, når regnen begynder inden for cirka ${leadMin} minutter. Vi lægger ${extraMin} minutter til, fordi der kun kommer et radarbillede hvert ${frameMin}. minut.`,
			caught: (leadMin: number, extraMin: number) =>
				`Vi havde varslet regnen, når der blev sendt et varsel højst ${leadMin} + ${extraMin} minutter, før den begyndte.`,
			missing: 'Mangler der et radarbillede, gætter vi ikke. Så tæller varslet ikke med.'
		},
		generatedAt: (when: string) => `Beregnet ${when}.`,
		/**
		 * To aldre, fordi siden har to: den levende halvdel bygges om hver
		 * time, pålidelighedsdiagrammerne én gang i døgnet.
		 */
		refreshedAt: (updated: string, built: string) =>
			`Opdateret ${updated} · fuld beregning ${built}.`,
		/** Procenttegn med dansk mellemrum; bruges overalt på siden. */
		percent: (value: number) => `${value} %`,
		headline: {
			reliabilityTitle: 'Passer sandsynlighederne?',
			reliabilityBoth: (said: string, radar: string, gauge: string) =>
				`Når vi siger ${said}, regner det ${radar} af gangene målt på radaren og ${gauge} målt på regnmålerne.`,
			reliabilityRadar: (said: string, radar: string) =>
				`Når vi siger ${said}, regner det ${radar} af gangene målt på radaren.`,
			reliabilityGauge: (said: string, gauge: string) =>
				`Når vi siger ${said}, regner det ${gauge} af gangene målt på regnmålerne.`,
			reliabilityLead: (lead: number, n: string) =>
				`Prognoser ${lead} minutter frem · ${n} sammenligninger.`,
			reliabilityLeadPair: (radarLead: number, gaugeLead: number) =>
				`Radar ${radarLead} minutter frem · regnmålere ${gaugeLead} minutter frem.`,
			warningsTitle: 'Holder varslerne?',
			warningsLate: (
				total: string,
				days: number,
				hits: string,
				falseAlarms: string,
				minutes: string
			) =>
				`Af ${total} varsler over ${days} målte dage blev ${hits} fulgt af regn ved måleren inden for vinduet, ${falseAlarms} var falske alarmer, og det midterste varsel kom ${minutes} minutter for sent.`,
			warningsEarly: (
				total: string,
				days: number,
				hits: string,
				falseAlarms: string,
				minutes: string
			) =>
				`Af ${total} varsler over ${days} målte dage blev ${hits} fulgt af regn ved måleren inden for vinduet, ${falseAlarms} var falske alarmer, og det midterste varsel kom ${minutes} minutter for tidligt.`,
			warningsOnTime: (total: string, days: number, hits: string, falseAlarms: string) =>
				`Af ${total} varsler over ${days} målte dage blev ${hits} fulgt af regn ved måleren inden for vinduet, ${falseAlarms} var falske alarmer, og det midterste varsel ramte tiden.`,
			warningsRates: (pod: string, far: string, stations: string) =>
				`Vi fangede ${pod} af regnen ved ${stations} stationer; ${far} af varslerne var falske.`,
			marginTitle: 'Er vi bedre end ingenting?',
			marginBeats: (horizon: number, points: string) =>
				`${horizon} minutter frem slår vi “antag at intet flytter sig” med ${points} CSI-point.`,
			marginBehind: (horizon: number, points: string) =>
				`${horizon} minutter frem ligger vi ${points} CSI-point under “antag at intet flytter sig”.`,
			marginTied: (horizon: number) =>
				`${horizon} minutter frem ligger vi lige med “antag at intet flytter sig”.`,
			marginDetail: (advection: string, persistence: string, frames: string) =>
				`CSI ${advection} mod ${persistence} · målt over ${frames} radarbilleder.`
		},
		reliability: {
			title: 'Når vi siger en sandsynlighed',
			intro: 'Hver prik samler de prognoser, der lovede omtrent det samme: vandret hvad vi sagde, lodret hvor ofte det så regnede. Ligger prikken på diagonalen, er 70 % 70 % værd. Ligger den under, lover vi for meget.',
			markerNote: 'Prikkens størrelse viser, hvor mange prognoser der ligger bag den.',
			radar: 'Radar',
			gauge: 'Regnmålere',
			perfect: 'Perfekt kalibrering',
			axisX: 'Sagt sandsynlighed',
			axisY: 'Det regnede',
			panel: (lead: number) => `${lead} minutter frem`,
			brierRadar: (value: string) => `Brier radar ${value}`,
			brierGauge: (value: string) => `Brier målere ${value}`,
			tableToggle: 'Vis tallene som tabel',
			tableCaption: (lead: number) => `Kalibrering ${lead} minutter frem`,
			colBin: 'Sagt',
			colRadar: 'Radar: det regnede',
			colRadarN: 'Radar: n',
			colGauge: 'Målere: det regnede',
			colGaugeN: 'Målere: n',
			empty: '—',
			none: 'Kalibreringen er ikke målt endnu.'
		},
		stations: {
			title: 'Målerne, én for én',
			intro: 'Hver prik er en DMI-station. Farven viser, hvor stor en del af regnen ved stationen vi nåede at varsle. Hvor der er for få varsler til det tal, er prikken farvet efter Brier-scoren i stedet og tegnet som en ring.',
			mapLabel: 'Kort over Danmark med DMI’s målestationer',
			legendTitle: (national: string) =>
				`Andel af regnen vi varslede, målt mod landsgennemsnittet på ${national}`,
			legendTitleAbsolute: 'Andel af regnen vi varslede',
			legendNote:
				'Farverne sammenligner hver station med landsgennemsnittet: en prik under det ligger under gennemsnittet, ikke nødvendigvis en station, hvor varslerne svigter.',
			legendPoor: (edge: string) => `under ${edge}`,
			legendFair: (from: string, to: string) => `${from}–${to}`,
			legendGood: (from: string, to: string) => `${from}–${to}`,
			legendBest: (edge: string) => `over ${edge}`,
			legendUnknown: 'ingen score',
			legendBrier: 'Ring: farven kommer fra Brier-scoren, ikke fra andelen.',
			hint: 'Peg på en prik for at se stationens tal — de står også i listen nedenfor.',
			stationLabel: (name: string, kind: string) => `${name} (${kind})`,
			stationPod: (pod: string) => `Varslet regn: ${pod}`,
			stationFar: (far: string) => `falske varsler: ${far}`,
			stationBrier: (brier: string) => `Brier ${brier}`,
			stationEvents: (events: string, warnings: string) =>
				`${events} regnhændelser, ${warnings} varsler`,
			stationNoScore: 'For få varsler til en score',
			none: 'Der er endnu ingen stationer at vise.'
		},
		rainingNow: {
			title: '“Det regner her nu”',
			sentence: (agreement: string, pod: string, far: string) =>
				`Når vi melder om regn ved en måler, passer det ${agreement} af tiden: vi fanger ${pod} af de våde ti-minutter, og ${far} af vores våde meldinger var tørre på jorden.`,
			comparison: (observation: string) =>
				`Det rå radarbillede alene ville have ramt ${observation}.`,
			detail: (slots: string) => `Målt over ${slots} ti-minutters intervaller.`,
			none: 'Ikke målt endnu.'
		},
		events: {
			title: 'De seneste efterprøvede varsler',
			intro: 'De nyeste varsler, holdt op mod regnmåleren på stationen.',
			colStation: 'Station',
			colWarned: 'Varslet',
			colSaid: 'Vi sagde',
			colHappened: 'Hvad skete der',
			colError: 'Afvigelse',
			said: (min: number, probability: string) => `regn om ca. ${min} min (${probability})`,
			onset: (time: string) => `regn kl. ${time}`,
			noRain: 'ingen regn',
			early: (min: number) => `${min} min for tidligt`,
			late: (min: number) => `${min} min for sent`,
			onTime: 'ramte tiden',
			empty: '—',
			none: 'Der er endnu ingen efterprøvede varsler.'
		},
		/**
		 * “Sådan vælger vi, hvornår vi varsler” — de tilpassede tærskler.
		 * Reglen er en måling, ikke en indstilling, og her siger siden det
		 * med ord, en modtager kan efterprøve.
		 */
		thresholds: {
			title: 'Sådan vælger vi, hvornår vi varsler',
			intro: (leadMin: number) =>
				`For hver varslingstid afspiller vi varslingsreglen ved hver eneste tærskel hen over måneders gemte prognoser, holder hver afspilning op mod DMI’s regnmålere og beholder den tærskel, der rammer flest varsler rigtigt uden at skære varslingstiden ned under ${leadMin} minutter. Ingen vælger tallene i hånden.`,
			introNoLead:
				'For hver varslingstid afspiller vi varslingsreglen ved hver eneste tærskel hen over måneders gemte prognoser, holder hver afspilning op mod DMI’s regnmålere og beholder den tærskel, der rammer flest varsler rigtigt. Ingen vælger tallene i hånden.',
			fittedAt: (when: string) => `Tilpasset ${when}.`,
			fallbackNote: (pct: number) =>
				`En varslingstid med for lidt datagrundlag varsler ved ${pct} %, indtil den har nok.`,
			none: 'Tærsklerne er ikke tilpasset endnu.',
			colHorizon: 'Varslingstid',
			colThreshold: 'Varsler ved',
			colPrecision: 'Ret, når vi varslede',
			colRecall: 'Regn vi fangede',
			colF1: 'F1',
			colWarnings: 'Varsler bedømt',
			horizon: (min: number) => `${min} min`,
			insufficient: 'For lidt data — standarden bruges.',
			disagrees: 'Radar og regnmålere er uenige her; regnmålerne vinder.',
			empty: '—'
		},
		methods: {
			title: 'Sådan er det målt',
			radarTitle: 'Radaren som sandhed',
			radarBody:
				'Radaren dækker hele landet og ser hver eneste byge, også dem der aldrig rammer en måler. Til gengæld ser den ikke sig selv: den måler den kraftigste ekko i søjlen over jorden, så virga, smeltelaget og støj fra bygninger og vindmøller tæller med som regn — og tærsklen for “regn” er vores egen.',
			gaugeTitle: 'Regnmålerne som sandhed',
			gaugeBody:
				'Regnmålerne måler det, man mærker: vand i en tragt på jorden. Til gengæld er de omkring hundrede punkter i hele landet, de tæller i ti-minutters kasser, de kan ikke se mindre end 0,1 mm, og i blæst fanger de mindre end der falder.',
			rulesTitle: 'Reglerne bag tallene',
			wetRule: 'Våd måler',
			onsetRule: 'Regnens start',
			threshold: 'Tærskel for regn',
			thresholdValue: (mmH: string) => `${mmH} mm/t`,
			frameAge: 'Radarbilledets alder',
			frameAgeValue: (min: string, max: string) => `${min}–${max} minutter`,
			subscriberRule: 'Hvornår et varsel sendes',
			subscriberRuleValue: (
				threshold: string,
				lead: number,
				persistence: number,
				rearm: number
			) =>
				`Sandsynlighed over ${threshold} inden for ${lead} minutter, bekræftet i ${persistence} cyklusser i træk, og tidligst et nyt varsel ${rearm} minutter senere.`,
			/** Startreglen (S11); `post` er null, når startsandsynligheden alene afgør. */
			subscriberRuleOnsetValue: (
				onset: string,
				post: string | null,
				lead: number,
				persistence: number,
				rearm: number
			) =>
				`Sandsynlighed for, at regnen begynder inden for ${lead} minutter, mindst ${onset}${post ? ` og sandsynlighed for regn mindst ${post}` : ''}, bekræftet i ${persistence} cyklusser i træk, og tidligst et nyt varsel ${rearm} minutter senere.`,
			leadErrorNote:
				'En positiv afvigelse betyder, at regnen allerede var i gang, da varslet sagde den ville komme — varslet kom for sent.',
			windowsTitle: 'Perioder',
			radarWindow: (from: string, to: string, events: string, points: string) =>
				`Radar: ${from}–${to}, ${events} regnhændelser, ${points} sammenligninger.`,
			gaugeWindow: (from: string, to: string, events: string, stations: string) =>
				`Regnmålere: ${from}–${to}, ${events} hændelser på ${stations} stationer.`,
			liveWindow: (days: number, from: string, to: string) =>
				`Varsler: de seneste ${days} dage (${from}–${to}).`,
			cadence: 'Alle tal på siden beregnes forfra hver nat.',
			sourcesTitle: 'Kilder',
			sourceRadar: 'Radar',
			sourceGauges: 'Regnmålere',
			attribution: 'Radardata og observationer: DMI.'
		}
	},
	data: {
		title: 'Data og kilder',
		radarTitle: 'Radardata',
		radarBody:
			'Radarkompositterne kommer fra DMI Open Data og bruges under DMI’s vilkår for frie data, som kræver kildeangivelse. DMI har intet ansvar for de afledte produkter på denne side.',
		radarLink: 'DMI Open Data',
		basemapTitle: 'Baggrundskort',
		basemapBody:
			'Baggrundskortet er Protomaps-kortlag bygget på OpenStreetMap-data og hostet på vores egen server som én pmtiles-fil. Ingen tredjeparts kortserver er involveret.',
		basemapLinkOsm: '© OpenStreetMap-bidragydere',
		basemapLinkProtomaps: 'Protomaps',
		boundaryTitle: 'Landegrænser',
		boundaryBody:
			'Danmarks omrids, der bruges i kalibreringen, kommer fra Natural Earth og er public domain.',
		boundaryLink: 'Natural Earth',
		methodTitle: 'Metode og litteratur',
		methodBody:
			'Nowcastet bygger på optisk flow og Lagrangesk fremskrivning samt STEPS-ensemblet fra pysteps (Pulkkinen m.fl. 2019). Sammenligningsgrundlaget for forventet dygtighed er Imhoff m.fl. 2020 over hollandske lavlandsområder.'
	},
	privacy: {
		title: 'Privatliv',
		lead: 'Den korte version: siden indsamler ingenting om dig.',
		points: [
			'Ingen konti, ingen login, ingen nyhedsbreve.',
			'Ingen analyseværktøjer, ingen trackere, ingen annoncer.',
			'Ingen cookies. Det eneste, der gemmes i din browser, er dit valg af sprog (localStorage).',
			'Trykker du “brug min placering”, bliver koordinaterne brugt i din egen browser til at slå prognosen op i de kort, du allerede har hentet. De sendes ikke videre.',
			'Beskeder slår du selv til. Gør du det, gemmer serveren din browsers push-adresse, det punkt du valgte og dine indstillinger, så længe beskeden er slået til. De slettes, når du trykker “stop besked”, eller når push-tjenesten melder adressen død. Selve beskeden sendes gennem browserproducentens push-tjeneste (Apple, Google eller Mozilla).',
			'Serveren logger almindelige webforespørgsler for at kunne drives, og de bruges ikke til andet.'
		],
		contactTitle: 'Spørgsmål',
		contactBody: 'Spørgsmål om data kan stilles som et issue på GitHub.'
	},
	support: {
		title: 'Støt projektet',
		lead: 'Siden er gratis og uden reklamer. Den kører på en lille server derhjemme, og det er hele driftsbudgettet.',
		body: 'Der er ingen donationslinks endnu. Når de kommer, står de her — indtil da er den bedste støtte at bruge siden, melde fejl og fortælle andre om den.',
		soonTitle: 'På vej',
		soon: 'GitHub Sponsors og Ko-fi aktiveres senere.',
		thanks: 'Tak fordi du kigger med.'
	},
	error: {
		title: 'Siden findes ikke',
		body: 'Den side, du leder efter, findes ikke.',
		backToMap: 'Tilbage til kortet'
	},
	/**
	 * Ordlyden, når tallene er holdt op mod radaren i stedet for regnmålerne.
	 * Samme stier som ovenfor; kun de sætninger, der siger noget andet, står
	 * her (se ./truth.ts). Hvad “regn” og “rigtigt” betyder, står ét sted:
	 * `quality.definitions`.
	 */
	radarTruth: {
		panel: {
			gaugeCalibratedNote:
				'Procenterne viser, hvor sandsynligt det er, at radaren ser regn over stedet. Noget af den regn når aldrig jorden.',
			calibratedBadge: 'Efterprøvet',
			calibratedTooltip:
				'Vi har sammenlignet vores procenter med det, radaren så bagefter.',
			uncalibratedBadge: 'Ikke efterprøvet',
			uncalibratedTooltip:
				'Lige nu er procenterne ikke rettet til efter det, radaren plejer at vise bagefter.'
		},
		push: {
			factTable: (pct: number, date: string) =>
				`Du får besked ved mindst ${pct} %. Grænsen blev sat ${date} ud fra regnen på radaren.`,
			factTableUndated: (pct: number) =>
				`Du får besked ved mindst ${pct} %. Grænsen er sat ud fra regnen på radaren.`,
			factOnset: (onsetPct: number, postPct: number, date: string | null) =>
				`Du får besked, når sandsynligheden for, at regnen begynder, er mindst ${onsetPct} %${postPct > 0 ? `, og sandsynligheden for regn er mindst ${postPct} %` : ''}. ${postPct > 0 ? 'Grænserne' : 'Grænsen'} ${date ? `blev sat ${date}` : 'er sat'} ud fra regnen på radaren.`,
			summaryOnset: (coordinates: string, leadMin: number, onsetPct: number, postPct: number) =>
				`Du får besked ved ${coordinates}, når sandsynligheden for, at regnen begynder inden for cirka ${leadMin} minutter, er mindst ${onsetPct} %${postPct > 0 ? `, og sandsynligheden for regn er mindst ${postPct} %` : ''}.`
		},
		about: {
			how: {
				4: 'Til sidst retter vi sandsynligheden til efter det, radaren plejer at vise bagefter, så “70 %” gerne skulle betyde 70 %.'
			},
			limits: {
				0: 'Radaren ser regn oppe i luften, ikke regn på jorden. Noget af den regn, den ser, når aldrig ned. Vi kan altså melde om regn, uden at du mærker noget, og i vores tal tæller det stadig som regn. Styrken, vi viser, er også oftere for høj end for lav.'
			},
			qualityBody:
				'Når vi siger 70 %, skal det gerne regne 7 ud af 10 gange. Det holder vi øje med ved at sammenligne prognoserne med det, radaren så bagefter.'
		},
		quality: {
			lead: 'Her sammenligner vi det, vi sagde, med det, radaren så bagefter. Når der står regn på siden, er det regn på radaren.',
			headline: {
				reliabilityTitle: 'Passer procenterne?',
				reliabilityRadar: (said: string, radar: string) =>
					`Når vi siger ${said}, ser radaren regn ${radar} af gangene.`,
				reliabilityLead: (lead: number, n: string) =>
					`Regn inden for ${lead} minutter · ${n} prognoser.`,
				warningsLate: (
					total: string,
					days: number,
					hits: string,
					falseAlarms: string,
					minutes: string
				) =>
					`Af ${total} varsler over ${days} dage var ${hits} rigtige og ${falseAlarms} forkerte. Regnen kom typisk ${minutes} min tidligere, end vi sagde.`,
				warningsEarly: (
					total: string,
					days: number,
					hits: string,
					falseAlarms: string,
					minutes: string
				) =>
					`Af ${total} varsler over ${days} dage var ${hits} rigtige og ${falseAlarms} forkerte. Regnen kom typisk ${minutes} min senere, end vi sagde.`,
				warningsOnTime: (total: string, days: number, hits: string, falseAlarms: string) =>
					`Af ${total} varsler over ${days} dage var ${hits} rigtige og ${falseAlarms} forkerte. Regnen kom typisk, da vi sagde.`,
				warningsRates: (pod: string, far: string, stations: string) =>
					`Når det begyndte at regne, havde vi varslet det ${pod} af gangene. ${far} af varslerne var forkerte. Målt på ${stations} steder.`,
				marginBeats: (horizon: number, points: string) =>
					`${horizon} minutter frem rammer vi bedre, end hvis vi gik ud fra, at regnen blev stående: ${points} point mere på en skala til 100.`,
				marginBehind: (horizon: number, points: string) =>
					`${horizon} minutter frem rammer vi dårligere, end hvis vi gik ud fra, at regnen blev stående: ${points} point mindre på en skala til 100.`,
				marginTied: (horizon: number) =>
					`${horizon} minutter frem rammer vi lige så godt, som hvis vi gik ud fra, at regnen blev stående.`,
				marginDetail: (advection: string, persistence: string, frames: string) =>
					`${advection} mod ${persistence}, hvor 1 er perfekt · målt på ${frames} radarbilleder.`
			},
			reliability: {
				intro: 'Hver prik samler de gange, hvor vi sagde omtrent det samme. Jo længere mod højre, jo højere procent sagde vi. Jo højere oppe, jo oftere så radaren regn. På den stiplede linje passer tallene. Under linjen lovede vi for meget, over linjen for lidt.',
				radar: 'Det, radaren så',
				perfect: 'Her passer tallene',
				axisX: 'Det sagde vi',
				axisY: 'Radaren så regn',
				tableCaption: (lead: number) => `Det, vi sagde, og det, radaren så: ${lead} minutter frem`,
				colBin: 'Vi sagde',
				colRadar: 'Radaren så regn',
				colRadarN: 'Antal prognoser',
				none: 'Det er ikke målt endnu.'
			},
			stations: {
				title: 'Sted for sted',
				intro: 'Hver prik er et sted, hvor vi holder øje med varslerne. Farven viser, hvor ofte vi havde varslet, når det begyndte at regne. Er der for få varsler på et sted, er prikken en ring, og farven viser i stedet, hvor godt procenterne passede.',
				mapLabel: 'Kort over Danmark med de steder, vi måler på',
				legendTitle: (national: string) =>
					`Hvor ofte vi havde varslet regnen (hele landet: ${national})`,
				legendTitleAbsolute: 'Hvor ofte vi havde varslet regnen',
				legendNote:
					'Farverne sammenligner hvert sted med hele landet. At et sted ligger under, betyder ikke, at varslerne ikke virker dér.',
				legendUnknown: 'for lidt at måle på',
				legendBrier: 'Ring: for få varsler. Farven viser, hvor godt procenterne passede.',
				hint: 'Peg på en prik for at se tallene for stedet. De står også i listen nedenfor.',
				stationLabel: (name: string, _kind: string) => `${name}`,
				stationPod: (pod: string) => `regn vi havde varslet: ${pod}`,
				stationFar: (far: string) => `forkerte varsler: ${far}`,
				stationBrier: (brier: string) => `procenternes fejl: ${brier} (0 er bedst)`,
				stationEvents: (events: string, warnings: string) =>
					`${events} prognoser, ${warnings} varsler`,
				stationNoScore: 'for få varsler til et tal',
				none: 'Der er endnu ingen steder at vise.'
			},
			rainingNow: {
				sentence: (agreement: string, pod: string, far: string) =>
					`Radarbilledet er altid lidt gammelt, så vi regner os frem til, om det regner lige nu. Da billedet for det øjeblik kom, passede det ${agreement} af gangene. Når billedet viste regn, havde vi sagt det ${pod} af gangene. Når vi sagde regn, viste billedet ingen regn ${far} af gangene.`,
				comparison: (observation: string) =>
					`Havde vi bare brugt det nyeste billede, vi havde, ville det have passet ${observation} af gangene.`,
				detail: (slots: string) => `Sammenlignet ${slots} gange.`
			},
			events: {
				intro: 'De nyeste varsler, og hvad radaren så bagefter.',
				colStation: 'Sted',
				noRain: 'ingen regn i tide'
			},
			thresholds: {
				intro: (_leadMin: number) =>
					'Vi har afspillet måneders gemte prognoser med mange forskellige grænser og sammenlignet hver afspilning med regnen på radaren. Vi bruger de grænser, der gav flest rigtige varsler, uden at der blev sendt for mange.',
				introNoLead:
					'Vi har afspillet måneders gemte prognoser med mange forskellige grænser og sammenlignet hver afspilning med regnen på radaren. Vi bruger de grænser, der gav flest rigtige varsler, uden at der blev sendt for mange.',
				fittedAt: (when: string) => `Grænserne er fra ${when}.`,
				fallbackNote: (pct: number) => `Hvor der er for lidt at måle på, varsler vi ved ${pct} %.`,
				none: 'Grænserne er ikke sat endnu.',
				colPrecision: 'Rigtige varsler',
				colRecall: 'Regn vi havde varslet',
				colWarnings: 'Antal varsler',
				insufficient: 'For lidt at måle på. Vi bruger standardgrænsen.'
			},
			methods: {
				radarTitle: 'Radaren ser regn i luften',
				radarBody:
					'Radaren dækker hele landet, men den ser regn oppe i luften, ikke regn på jorden. Noget af regnen når aldrig ned, og bygninger og vindmøller kan ligne regn. Et varsel kan altså være rigtigt her på siden, uden at du mærkede en dråbe.',
				subscriberRuleValue: (
					threshold: string,
					lead: number,
					persistence: number,
					rearm: number
				) =>
					`Når sandsynligheden for regn inden for ${lead} minutter er mindst ${threshold}${persistence > 1 ? ` ${persistence} gange i træk` : ''}. Der går mindst ${rearm} minutter, før du kan få et nyt.`,
				subscriberRuleOnsetValue: (
					onset: string,
					post: string | null,
					lead: number,
					persistence: number,
					rearm: number
				) =>
					`Når sandsynligheden for, at regnen begynder inden for cirka ${lead} minutter, er mindst ${onset}${post ? `, og sandsynligheden for regn er mindst ${post}` : ''}${persistence > 1 ? `, ${persistence} gange i træk` : ''}. Der går mindst ${rearm} minutter, før du kan få et nyt.`,
				leadErrorNote:
					'“For sent” i tabellen betyder, at regnen kom, før vi sagde. “For tidligt” betyder, at den kom senere.',
				radarWindow: (from: string, to: string, events: string, points: string) =>
					`Procenterne: ${from}–${to}, ${points} prognoser. Det begyndte at regne ${events} gange.`
			}
		}
	}
} as const;
