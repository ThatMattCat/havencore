<script>
	// An event's recording, seen through a viewport onto its very wide picture.
	//
	// The video, the overlay canvas, the corner picture and the controls are
	// all inside one element, `.player`. Full screen is asked for on that
	// element and never on the <video>, so the overlay and the controls come
	// along. Where a browser can only put a bare video in full screen (an
	// iPhone), the player is expanded over the page instead, with the same
	// parts.
	//
	// The video is placed with the arithmetic of $lib/cameras/player.js and
	// the overlay is drawn with the same numbers in the same frame, which is
	// what keeps boxes on their subjects under zoom, pan and follow. It is
	// drawn when the time, the view, a switch or the event changes, and on
	// every frame only while the video plays.
	import { onDestroy, onMount } from 'svelte';
	import { CloudOff, EyeOff, Layers, LocateFixed, MapIcon, Maximize, Minimize, Minus, PanelLeftClose, PanelLeftOpen, Pause, Play, Plus, Route, SquareDashed, TriangleAlert, VideoOff, Volume2, VolumeX } from '$lib/icons';
	import { media } from '$lib/cameras/api.js';
	import { COLORS, drawOverlay } from '$lib/cameras/overlay.js';
	import {
		ZOOM_MAX, ZOOM_MIN, aim, boxNear, boxOf, clamp, clampPan, clock, cornerFor, ease, frame, lanesOf, momentOf, nextSpeed,
		panTo, pans, ratioOf, recentre, secondsOf, shapeWords, snapZoom, tallness, windowOf, zoomAbout, zoomWords
	} from '$lib/cameras/player.js';
	import { prefs, remember } from '$lib/cameras/prefs.svelte.js';
	import { shell } from '$lib/cameras/shell.svelte.js';
	import { typing } from '$lib/cameras/shortcuts.js';
	import { homeClock } from '$lib/cameras/words.js';

	let {
		event,
		subjects, // every subject, each with `rows`; still ones and those in an ignore area are drawn on request
		zones = null, // the camera's shapes, or null when it has none
		camera = '', // the camera's name
		chosen = $bindable(''), // the subject that is followed
		lit = '', // the subject under the pointer or the focus, in a card
		wide = false, // the list is hidden to give the player the width
		onwide = undefined, // () => switch that. Left out: the button is not shown.
		cards = false, // subject cards follow below: leave room for the first one's head
		onmissing = undefined, // () => the worker says the video is not there (404)
		notice = null, // { icon, title, text, tone } over the still, when there is no clip to play
		children // one action for the notice
	} = $props();

	let slot = $state(), root = $state(), stage = $state(), video = $state(), canvas = $state(), controls = $state(), scrub = $state();
	let width = $state(0);
	let room = $state(360);
	let playing = $state(false);
	let now = $state(0); // the clip's seconds
	let loaded = $state(0); // the clip's length once the video knows it
	let zoom = $state(1);
	let pan = $state.raw({ px: 0, py: 0 });
	let following = $state(prefs.follow);
	let full = $state(''); // '', 'screen' (the browser's full screen) or 'page' (expanded over the page)
	let sound = $state(false);
	let broken = $state(''); // why the clip does not play: share, gone, decode or worker
	let grabbing = $state(false);
	let held = $state(0); // the player's height, kept free in the page while it is expanded
	let corner = $state('bottom'); // where the whole picture sits: it steps up when the followed subject is under it
	let frameId = 0;

	const calm = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

	const playable = $derived(!!event.has_video && !notice && !broken);
	const offset = $derived(event.video?.offset_ms ?? 0);
	const ratio = $derived(ratioOf(event));
	const length = $derived(loaded || event.duration_ms / 1000);
	const narrow = $derived(width > 0 && width < 560);
	const mode = $derived(playable ? prefs.mode : 'whole');
	const viewFor = (z, m) => frame({ vw: width, tall: tallness({ width, room, narrow, full: !!full }), ratio, mode: m, zoom: z, full: !!full });
	const view = $derived(viewFor(playable ? zoom : 1, mode));
	const movable = $derived(pans(view));
	const win = $derived(windowOf(view, pan));
	const t = $derived(momentOf(now, offset));
	const moving = $derived(subjects.filter((s) => !s.static && !s.ignored));
	const every = $derived(lanesOf(moving, { offset, length }));
	const lanes = $derived(every.slice(0, narrow ? 4 : 6));
	const stills = $derived(subjects.filter((s) => s.static && !s.ignored).length);
	const ignored = $derived(subjects.filter((s) => s.ignored).length);
	const samples = $derived(event.fluent?.samples ?? []);
	// Where the sensor fired, as a share of the clip. Not marked when the clip does not reach it.
	const fired = $derived(event.trigger?.source === 'sensors' && event.pre_roll_ms > offset && event.pre_roll_ms - offset < length * 1000 ? (event.pre_roll_ms - offset) / 1000 / length : null);
	const at = $derived(length ? clamp(now / length, 0, 1) * 100 : 0);
	const wall = $derived(homeClock(new Date(Date.parse(event.started_at) + t).toISOString(), event, true));
	const pips = $derived(movable ? moving.map((s) => ({ s, box: boxOf(s, t) })).filter((p) => p.box) : []);
	const trouble = $derived(notice ?? (broken ? {
		share: { icon: CloudOff, title: 'The share is unavailable', text: 'This event’s video is stored there. Its report is shown from the copy that was read.' },
		gone: { icon: VideoOff, title: 'The video is no longer stored', text: 'Only the report of this event is left.' },
		decode: { icon: TriangleAlert, title: 'This clip cannot be played here', text: 'The file is stored, but this browser could not read it as video.' },
		worker: { icon: TriangleAlert, title: 'The video could not be loaded', text: 'The camera worker did not answer.' }
	}[broken] : null));

	// --- Drawing ---------------------------------------------------------------

	function paint(easing) {
		if (!canvas || !view.vw) return;
		let next = clampPan(view, pan.px, pan.py);
		const subject = following && movable ? subjects.find((s) => s.id === chosen) : null;
		const box = subject ? boxNear(subject, t) : null;
		if (box) {
			const target = aim(view, box);
			next = easing && !calm ? ease(view, next, target) : target;
		}
		if (next.px !== pan.px || next.py !== pan.py) pan = next;
		const where = cornerFor(view, next, box, ratio, corner);
		if (where !== corner) corner = where;
		const density = window.devicePixelRatio || 1;
		const w = Math.round(view.vw * density), h = Math.round(view.vh * density);
		if (canvas.width !== w || canvas.height !== h) {
			canvas.width = w;
			canvas.height = h;
		}
		const ctx = canvas.getContext('2d');
		ctx.setTransform(density, 0, 0, density, 0, 0);
		drawOverlay(ctx, view.vw, view.vh, t, {
			subjects: playable ? subjects : [], zones: playable ? zones : null, samples, view, pan: next, chosen, lit,
			show: { boxes: prefs.boxes, paths: prefs.paths, zones: prefs.zones, still: prefs.still, ignored: prefs.ignored, live: prefs.live }
		});
	}

	function loop() {
		frameId = 0;
		const live = !!video && !video.paused && !video.ended;
		if (video) now = video.currentTime;
		paint(live);
		if (live) frameId = requestAnimationFrame(loop);
	}

	// Draw once now, and keep drawing while the video plays.
	function draw() {
		if (!frameId) frameId = requestAnimationFrame(loop);
	}

	$effect(() => {
		// Everything the picture depends on, apart from the video's own time and the pan.
		void [event, subjects, zones, prefs.boxes, prefs.paths, prefs.zones, prefs.still, prefs.ignored, prefs.live, view, chosen, lit, following, playable];
		draw();
	});

	// --- Size -------------------------------------------------------------------

	function scroller(from) {
		for (let el = from; el && el !== document.documentElement; el = el.parentElement) {
			if (/auto|scroll/.test(getComputedStyle(el).overflowY)) return el;
		}
		return null;
	}

	function measure() {
		if (!stage || !root) return;
		let left;
		if (full) left = root.clientHeight - (controls?.offsetHeight ?? 0);
		else {
			// What the pane has left under the picture's top edge, after the controls
			// and the head of the first subject card.
			const host = root.closest('[data-open-event]') ?? root;
			const pane = scroller(host);
			const above = stage.getBoundingClientRect().top - host.getBoundingClientRect().top;
			left = (pane ? pane.clientHeight : window.innerHeight) - above - (controls?.offsetHeight ?? 0) - (cards ? 112 : 18);
		}
		const before = view, wider = Math.abs(stage.clientWidth - width) >= 0.5, taller = Math.abs(left - room) >= 1;
		if (wider) width = stage.clientWidth;
		if (taller) room = left;
		// A picture that was put somewhere by hand keeps its middle in the middle.
		if ((wider || taller) && before.vw) pan = recentre(before, pan, view);
	}

	onMount(() => {
		const sized = new ResizeObserver(measure);
		sized.observe(stage);
		sized.observe(root);
		const host = root.closest('[data-open-event]');
		if (host) sized.observe(host);
		const changed = () => {
			const element = document.fullscreenElement ?? document.webkitFullscreenElement;
			full = element === root ? 'screen' : full === 'page' ? 'page' : '';
			measure();
			draw();
		};
		window.addEventListener('resize', measure);
		document.addEventListener('fullscreenchange', changed);
		document.addEventListener('webkitfullscreenchange', changed);
		measure();
		return () => {
			sized.disconnect();
			window.removeEventListener('resize', measure);
			document.removeEventListener('fullscreenchange', changed);
			document.removeEventListener('webkitfullscreenchange', changed);
		};
	});

	$effect(() => {
		// The controls appear, and change height with the lanes and the layout.
		void [playable, lanes.length, narrow, full, cards];
		if (!controls) return measure();
		const sized = new ResizeObserver(measure);
		sized.observe(controls);
		measure();
		return () => sized.disconnect();
	});

	onDestroy(() => {
		if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(frameId);
		// An expanded player was moved to the end of the page: put it back so that it leaves with its place.
		if (full === 'page' && slot && root) slot.appendChild(root);
	});

	// --- Playing ----------------------------------------------------------------

	function sync() {
		if (!video) return;
		playing = !video.paused && !video.ended;
		now = video.currentTime;
		if (Number.isFinite(video.duration) && video.duration > 0) loaded = video.duration;
		if (!sound) sound = !!(video.mozHasAudio || video.webkitAudioDecodedByteCount > 0 || video.audioTracks?.length);
		draw();
	}

	// The clip opens where the chosen subject comes into view, so that the
	// first picture already shows who it was.
	function ready() {
		video.playbackRate = prefs.speed;
		video.muted = prefs.muted;
		sync();
		const first = every.find((lane) => lane.id === chosen)?.start;
		if (first !== undefined && video.currentTime === 0) video.currentTime = Math.min(secondsOf(first, offset) + 0.5, Math.max(0, length - 0.1));
	}

	/** Move to a moment of the clip, in its seconds. */
	function seekTo(seconds) {
		if (!video || !Number.isFinite(seconds)) return;
		video.currentTime = clamp(seconds, 0, length);
		now = video.currentTime;
		draw();
	}

	/** Move the video to a moment of the analysis (its milliseconds). */
	export function seek(moment) {
		if (Number.isFinite(moment)) seekTo(secondsOf(moment, offset));
	}

	export function toggle() {
		if (!video) return;
		if (video.paused || video.ended) {
			if (video.ended || video.currentTime >= length - 0.05) video.currentTime = 0;
			video.play().catch(() => {});
		} else video.pause();
	}

	/** Choose a subject, follow it, and play from a moment of the analysis (or from where it comes into view). */
	export function showFrom(id, moment) {
		chosen = id;
		following = true;
		const from = moment ?? every.find((lane) => lane.id === id)?.start;
		if (from !== undefined) seek(from);
		(full ? root : slot)?.scrollIntoView({ block: 'nearest' });
		if (video?.paused) video.play().catch(() => {});
	}

	function choose(id, moment) {
		chosen = id;
		following = true;
		const subject = subjects.find((s) => s.id === id);
		if (moment !== undefined) seek(moment);
		else if (subject && !boxOf(subject, t)) {
			const first = every.find((lane) => lane.id === id)?.start;
			if (first !== undefined) seek(first + 500);
		}
		draw();
	}

	function speed() {
		remember({ speed: nextSpeed(prefs.speed) });
		if (video) video.playbackRate = prefs.speed;
	}

	function mute() {
		remember({ muted: !prefs.muted });
		if (video) video.muted = prefs.muted;
	}

	// Why the clip does not play: ask for its first byte and read the answer.
	async function failed() {
		let why = 'decode';
		try {
			const answer = await fetch(media.video(event.id), { headers: { Range: 'bytes=0-0' } });
			why = answer.status === 503 ? 'share' : answer.status === 404 ? 'gone' : answer.ok ? 'decode' : 'worker';
		} catch {
			why = 'worker';
		}
		playing = false;
		broken = why;
		if (why === 'gone') onmissing?.();
	}

	function again() {
		broken = '';
		loaded = 0;
		now = 0;
	}

	// --- The view ---------------------------------------------------------------

	function setZoom(wanted, cx, cy) {
		const next = snapZoom(wanted);
		if (next === zoom || !playable) return;
		// With Follow on the subject stays in the middle; otherwise the point under the pointer stays put.
		if (!following) pan = zoomAbout(view, pan, viewFor(next, mode), cx, cy);
		zoom = next;
		draw();
	}

	function setMode(next) {
		if (next === prefs.mode) return;
		pan = zoomAbout(view, pan, viewFor(zoom, next));
		remember({ mode: next });
		draw();
	}

	function follow(on) {
		following = on;
		remember({ follow: on });
		draw();
	}

	function move(dx, dy) {
		following = false;
		pan = clampPan(view, pan.px + dx, pan.py + dy);
		draw();
	}

	// Keep a drag when the pointer leaves the element. A pointer that is already gone cannot be kept.
	function capture(element, e) {
		try {
			element.setPointerCapture(e.pointerId);
		} catch {
			// The drag still works while the pointer is over the element.
		}
	}

	const pointers = new Map();
	let drag = null, pinch = 0, tapped = 0;
	const apart = () => {
		const [a, b] = [...pointers.values()];
		return { far: Math.hypot(a[0] - b[0], a[1] - b[1]), x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2 };
	};

	function down(e) {
		if (e.button > 0 || e.target.closest('.navi, .zoom, .notice')) return;
		capture(stage, e);
		pointers.set(e.pointerId, [e.clientX, e.clientY]);
		if (pointers.size === 1) drag = { x: e.clientX, y: e.clientY, px: pan.px, py: pan.py, moved: false };
		else if (pointers.size === 2) pinch = apart().far / zoom;
	}

	function moved(e) {
		if (!pointers.has(e.pointerId)) return;
		pointers.set(e.pointerId, [e.clientX, e.clientY]);
		if (pointers.size === 2) {
			const { far, x, y } = apart(), box = stage.getBoundingClientRect();
			if (pinch > 0) setZoom(far / pinch, x - box.left, y - box.top);
			if (drag) drag.moved = true;
			return;
		}
		if (!drag) return;
		const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
		if (!drag.moved && Math.hypot(dx, dy) < 4) return;
		drag.moved = true;
		if (!movable) return;
		grabbing = true;
		following = false;
		pan = clampPan(view, drag.px + dx, drag.py + dy);
		draw();
	}

	function up(e) {
		if (!pointers.delete(e.pointerId)) return;
		grabbing = false;
		if (drag && !drag.moved && e.type === 'pointerup' && playable) {
			// Two quick presses switch between the whole picture and the filled height.
			const time = performance.now();
			if (time - tapped < 320) {
				setMode(prefs.mode === 'whole' ? 'fill' : 'whole');
				tapped = 0;
			} else tapped = time;
		}
		if (!pointers.size) drag = null;
		else {
			// One finger of a pinch is still down: it goes on as a drag from here.
			const [[x, y]] = [...pointers.values()];
			drag = { x, y, px: pan.px, py: pan.py, moved: true };
		}
	}

	function wheel(e) {
		// The page scrolls with a plain wheel; in full screen there is nothing to scroll.
		if (!playable || !(e.ctrlKey || e.metaKey || full)) return;
		e.preventDefault();
		const box = stage.getBoundingClientRect();
		setZoom(zoom + (e.deltaY < 0 ? 0.5 : -0.5), e.clientX - box.left, e.clientY - box.top);
	}

	$effect(() => {
		if (!stage) return;
		stage.addEventListener('wheel', wheel, { passive: false });
		return () => stage.removeEventListener('wheel', wheel);
	});

	// The corner picture: press or drag in it to move the viewport there.
	function navigate(e) {
		const box = e.currentTarget.getBoundingClientRect();
		following = false;
		pan = panTo(view, (e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height);
		draw();
	}
	function naviDown(e) {
		capture(e.currentTarget, e);
		navigate(e);
	}
	const naviMove = (e) => { if (e.currentTarget.hasPointerCapture(e.pointerId)) navigate(e); };

	// The scrub bar.
	function scrubTo(e) {
		const box = scrub.getBoundingClientRect();
		seekTo(clamp((e.clientX - box.left) / box.width, 0, 1) * length);
	}
	function scrubDown(e) {
		capture(scrub, e);
		scrubTo(e);
	}
	const scrubMove = (e) => { if (scrub.hasPointerCapture(e.pointerId)) scrubTo(e); };
	function scrubKey(e) {
		const step = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: -1, ArrowUp: 1, Home: -1e9, End: 1e9 }[e.key];
		if (!step) return;
		e.preventDefault();
		e.stopPropagation();
		seekTo(now + step * (e.shiftKey ? 5 : 1));
	}

	function lane(e, id) {
		const box = e.currentTarget.getBoundingClientRect();
		choose(id, momentOf(clamp((e.clientX - box.left) / box.width, 0, 1) * length, offset));
	}

	// --- Full screen ------------------------------------------------------------

	export async function fullscreen() {
		// The browser's own word comes first: it has the player full screen a moment before it
		// says so here, and a second f in that moment must leave, not ask again.
		const has = (document.fullscreenElement ?? document.webkitFullscreenElement) === root;
		if (full === 'screen' || has) return (document.exitFullscreen ?? document.webkitExitFullscreen)?.call(document);
		if (full === 'page') return shrink();
		const request = root.requestFullscreen ?? root.webkitRequestFullscreen;
		if (request && (document.fullscreenEnabled ?? document.webkitFullscreenEnabled)) {
			try {
				await request.call(root);
				screen.orientation?.lock?.('landscape').catch(() => {});
				return;
			} catch {
				// Refused: expand over the page instead.
			}
		}
		expand();
	}

	// Expanded over the page: the player moves to the end of the document so
	// that no pane, container or clipped ancestor can hold it back, and takes
	// the whole window. Its place in the page is kept free meanwhile.
	function expand() {
		const was = playing;
		held = root.offsetHeight;
		document.body.appendChild(root);
		full = 'page';
		if (was && video?.paused) video.play().catch(() => {});
		measure();
		draw();
	}

	function shrink() {
		const was = playing;
		slot.appendChild(root);
		full = '';
		held = 0;
		if (was && video?.paused) video.play().catch(() => {});
		measure();
		draw();
		slot.scrollIntoView({ block: 'nearest' });
	}

	/** Esc on the page: leave the full screen. False when the player did not have it. */
	export function leaveFull() {
		if (!full) return false;
		fullscreen();
		return true;
	}

	// The page and the list need to know that the player has the screen.
	$effect(() => {
		shell.full = !!full;
		return () => (shell.full = false);
	});

	// --- Keyboard ---------------------------------------------------------------
	// (t, the wide player, is the event view's: it also works with no clip to play.)
	// Space plays and pauses, ← → move 1 s (5 s with Shift), f is full screen,
	// z the whole picture or the filled height, c follow, b p boxes and paths,
	// + − zoom, 1…9 choose a subject. Zoomed in with Follow off, the arrow
	// keys move the picture instead (Shift ← → still move in time). Nothing
	// fires while typing, in a menu or under a dialog. Esc is the page's: it
	// calls leaveFull() before anything else it would do.
	function keydown(e) {
		if (!playable || e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented || typing(e)) return;
		const on = e.target;
		const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
		if (key === ' ') {
			// On a button, a link, a checkbox or a slider, Space belongs to that control.
			if (on.closest?.('button, a, summary, input, [role=slider]')) return;
			e.preventDefault();
			return toggle();
		}
		const arrow = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[key];
		if (arrow) {
			// With the focus in the list, up and down scroll the list.
			if (zoom > 1 && !following && movable && !e.shiftKey && (arrow[0] || !on.closest?.('.list'))) {
				e.preventDefault();
				return move(-arrow[0] * 60, -arrow[1] * 60);
			}
			if (!arrow[0]) return;
			e.preventDefault();
			return seekTo(now + arrow[0] * (e.shiftKey ? 5 : 1));
		}
		const act = {
			f: fullscreen,
			z: () => setMode(prefs.mode === 'whole' ? 'fill' : 'whole'),
			c: () => follow(!following),
			b: () => remember({ boxes: !prefs.boxes }),
			p: () => remember({ paths: !prefs.paths }),
			m: () => sound && mute(),
			'+': () => setZoom(zoom + 0.5),
			'=': () => setZoom(zoom + 0.5),
			'-': () => setZoom(zoom - 0.5)
		}[key];
		if (act) {
			e.preventDefault();
			return act();
		}
		if (/^[1-9]$/.test(key) && lanes[+key - 1]) {
			e.preventDefault();
			choose(lanes[+key - 1].id);
		}
	}
</script>

<svelte:window onkeydown={keydown} />

<div class="slot" bind:this={slot} style:min-height={held ? `${held}px` : null}>
	<div class="ui player" data-player data-full={full || null} bind:this={root}>
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div
			class="stage" class:movable class:grabbing class:tall={view.sh > view.vh + 1} bind:this={stage}
			role="group" aria-label="{camera || 'Camera'} picture, {shapeWords(ratio)}{playable ? '. Drag to move it, press twice for the whole picture.' : ''}"
			style:height="{view.vh}px"
			onpointerdown={down} onpointermove={moved} onpointerup={up} onpointercancel={up}
		>
			{#if playable}
				<!-- No `controls`: the browser's own would offer a full screen of the bare video. -->
				<!-- svelte-ignore a11y_media_has_caption -->
				<video
					class="pic" bind:this={video} src={media.video(event.id)} playsinline disablepictureinpicture preload="metadata" tabindex="-1"
					style:width="{view.sw}px" style:height="{view.sh}px" style:transform="translate({pan.px}px, {pan.py}px)"
					onloadedmetadata={ready} onloadeddata={sync} onplay={sync} onpause={sync} onended={sync}
					onseeking={sync} onseeked={sync} ontimeupdate={sync} ondurationchange={sync} onerror={failed}
				></video>
			{:else}
				<img class="pic" src={media.thumb(event.id)} alt="" draggable="false"
					style:width="{view.sw}px" style:height="{view.sh}px" style:transform="translate({pan.px}px, {pan.py}px)" />
			{/if}
			<canvas bind:this={canvas} aria-hidden="true"></canvas>
			{#if playable && movable}
				<div class="navi" class:up={corner === 'top'} style:aspect-ratio={ratio} title="The whole picture. Press or drag to look there."
					onpointerdown={naviDown} onpointermove={naviMove}>
					<img src="{media.thumb(event.id)}?kind=wide&size=2{event.thumbs?.v ? `&v=${event.thumbs.v}` : ''}" alt="" draggable="false" />
					{#each pips as pip (pip.s.id)}
						<i class="pip" style:left="{((pip.box[0] + pip.box[2]) / 2) * 100}%" style:top="{((pip.box[1] + pip.box[3]) / 2) * 100}%" style:background={COLORS[pip.s.label] ?? '#fff'}></i>
					{/each}
					<span class="win" style:left="{win.left * 100}%" style:top="{win.top * 100}%" style:width="{win.width * 100}%" style:height="{win.height * 100}%"></span>
				</div>
			{/if}
			{#if playable}
				<span class="zoom" role="group" aria-label="Zoom">
					<button aria-label="Zoom in" title="Zoom in (+)" disabled={zoom >= ZOOM_MAX} onclick={() => setZoom(zoom + 0.5)}><Plus size={15} aria-hidden="true" /></button>
					<span class="num" aria-live="polite">{zoomWords(zoom)}</span>
					<button aria-label="Zoom out" title="Zoom out (−)" disabled={zoom <= ZOOM_MIN} onclick={() => setZoom(zoom - 0.5)}><Minus size={15} aria-hidden="true" /></button>
				</span>
			{/if}
			{#if trouble}
				<div class="notice" class:soft={!!notice && !notice.tone} role="status">
					<trouble.icon aria-hidden="true" />
					<strong>{trouble.title}</strong>
					<span>{trouble.text}</span>
					{#if notice}{@render children?.()}
					{:else}
						<span class="acts">
							<button class="btn sm" onclick={again}>Try again</button>
							{#if broken === 'decode'}<a class="btn sm quiet" href={media.original(event.id)} download>Original file</a>{/if}
						</span>
					{/if}
				</div>
			{/if}
		</div>

		{#if playable}
			<div class="controls" bind:this={controls}>
				<button class="playbtn" aria-label={playing ? 'Pause' : 'Play'} title="{playing ? 'Pause' : 'Play'} (Space)" onclick={toggle}>
					{#if playing}<Pause aria-hidden="true" />{:else}<Play aria-hidden="true" />{/if}
				</button>
				<span class="clock num" title="{wall} on the home’s clock"><b>{clock(now)}</b> / {clock(length)}</span>
				<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
				<div
					class="scrub" bind:this={scrub} role="slider" tabindex="0" aria-label="Position in the recording"
					aria-valuemin="0" aria-valuemax={Math.round(length)} aria-valuenow={Math.round(now)} aria-valuetext="{clock(now)} of {clock(length)}"
					onpointerdown={scrubDown} onpointermove={scrubMove} onkeydown={scrubKey}
				>
					<span class="track"></span>
					<span class="done" style:width="{at}%"></span>
					{#if fired !== null}<span class="mark" style:left="{fired * 100}%" title="The sensor fired here"></span>{/if}
					<span class="knob" style:left="{at}%"></span>
				</div>
				<button class="toggle speed num" aria-label="Playback speed, {prefs.speed}×" title="Playback speed" onclick={speed}>{prefs.speed}×</button>
				{#if sound}
					<button class="toggle icon mute" aria-pressed={prefs.muted} aria-label="Mute" title="Mute (m)" onclick={mute}>
						{#if prefs.muted}<VolumeX aria-hidden="true" />{:else}<Volume2 aria-hidden="true" />{/if}
					</button>
				{/if}
				{#if onwide && !narrow && !full}
					<button class="toggle icon wide" aria-pressed={wide} aria-label="Wide player" title="Wide player: hide the list (t)" onclick={onwide}>
						{#if wide}<PanelLeftOpen aria-hidden="true" />{:else}<PanelLeftClose aria-hidden="true" />{/if}
					</button>
				{/if}
				<button class="toggle icon full" aria-pressed={!!full} aria-label="Full screen" title="Full screen (f)" onclick={fullscreen}>
					{#if full}<Minimize aria-hidden="true" />{:else}<Maximize aria-hidden="true" />{/if}
				</button>

				{#each lanes as row, i (row.id)}
					<button class="lane-label" aria-pressed={chosen === row.id} data-lit={lit === row.id || null} title="Show and follow (key {i + 1})" onclick={() => choose(row.id)}>
						<i style:background={COLORS[row.kind] ?? '#fff'}></i><span>{row.title}</span>
					</button>
					<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
					<div class="tl" data-lane={row.id} data-lit={lit === row.id || chosen === row.id || null} style:color={COLORS[row.kind] ?? '#fff'} title="{row.title}: press to jump there" onclick={(e) => lane(e, row.id)}>
						{#each row.gaps as gap}<i class="gap" style:left="{gap.from * 100}%" style:width="{(gap.to - gap.from) * 100}%"></i>{/each}
						{#each row.bars as bar}<i class="bar" style:left="{bar.from * 100}%" style:width="{(bar.to - bar.from) * 100}%"></i>{/each}
						<span class="now" style:left="{at}%"></span>
					</div>
				{/each}
				{#if every.length > lanes.length}<span class="more">and {every.length - lanes.length} more below</span>{/if}

				<div class="viewbar">
					<div class="layers" role="group" aria-label="Drawn over the picture">
						<button class="toggle" aria-pressed={prefs.boxes} title="Boxes (b)" onclick={() => remember({ boxes: !prefs.boxes })}><SquareDashed aria-hidden="true" />Boxes</button>
						<button class="toggle" aria-pressed={prefs.paths} title="Paths (p). Dotted where the subject was not seen." onclick={() => remember({ paths: !prefs.paths })}><Route aria-hidden="true" />Paths</button>
						<button class="toggle" aria-pressed={prefs.zones && !!zones} disabled={!zones} title={zones ? 'Zones' : 'No zones drawn on this camera'} onclick={() => remember({ zones: !prefs.zones })}><MapIcon aria-hidden="true" />Zones</button>
						{#if stills}
							<button class="toggle" aria-pressed={prefs.still} title="Parked cars and other things that never moved" onclick={() => remember({ still: !prefs.still })}><Layers aria-hidden="true" />Still<span class="tag num">{stills}</span></button>
						{/if}
						{#if ignored}
							<button class="toggle" aria-pressed={prefs.ignored} title="Subjects that stayed inside an ignore area" onclick={() => remember({ ignored: !prefs.ignored })}><EyeOff aria-hidden="true" />Ignored<span class="tag num">{ignored}</span></button>
						{/if}
					</div>
					<span class="sp"></span>
					<div class="seg" role="group" aria-label="View">
						<button aria-pressed={prefs.mode === 'whole'} title="The whole picture (z)" onclick={() => setMode('whole')}>Whole</button>
						<button aria-pressed={prefs.mode === 'fill'} title="Fill the height and look through a window (z)" onclick={() => setMode('fill')}>Fill</button>
					</div>
					<button class="toggle follow" aria-pressed={following} aria-label="Follow" title="Keep the chosen subject in the middle (c)" onclick={() => follow(!following)}><LocateFixed aria-hidden="true" /><span>Follow</span></button>
				</div>
			</div>
		{/if}
	</div>
</div>

<style>
	.player { background: #0a0c13; border-block: 1px solid var(--edge); container: player / inline-size; }
	/* Full screen, the browser's or expanded over the page: the picture takes what the controls leave. */
	.player[data-full] { position: fixed; inset: 0; z-index: 90; width: 100%; height: 100%; display: flex; flex-direction: column; justify-content: center; border: 0; overscroll-behavior: contain; }
	.player[data-full] .stage { flex: none; }

	.stage { position: relative; overflow: hidden; isolation: isolate; background: #04050a; user-select: none; -webkit-user-select: none; touch-action: pan-y; min-height: 60px; }
	/* A picture taller than its viewport moves both ways: the page does not scroll from it. */
	.stage.tall, .player[data-full] .stage { touch-action: none; }
	.stage.movable { cursor: grab; }
	.stage.grabbing { cursor: grabbing; }
	.pic { position: absolute; left: 0; top: 0; display: block; max-width: none; transform-origin: 0 0; object-fit: fill; will-change: transform; background: #000; }
	img.pic { filter: brightness(.62); }
	canvas { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 1; }

	.navi { position: absolute; left: 10px; bottom: 10px; z-index: 2; width: min(40%, 230px); border-radius: 7px; overflow: hidden; background: #000; box-shadow: 0 0 0 1px #ffffff40, 0 6px 18px #000a; cursor: pointer; touch-action: none; }
	.navi.up { bottom: auto; top: 10px; }
	.navi img { display: block; width: 100%; height: 100%; object-fit: fill; opacity: .9; }
	.navi .win { position: absolute; border: 1.5px solid #fff; background: #ffffff24; border-radius: 4px; pointer-events: none; }
	.navi .pip { position: absolute; width: 6px; height: 6px; margin: -3px 0 0 -3px; border-radius: 50%; box-shadow: 0 0 0 1.5px #000a; pointer-events: none; }

	.zoom { position: absolute; right: 10px; bottom: 10px; z-index: 2; display: grid; justify-items: center; padding: 2px; border-radius: 10px; background: #0c0e16d9; box-shadow: 0 0 0 1px #ffffff26, 0 6px 18px #000a; font-size: 11px; font-weight: 600; color: var(--secondary); }
	.zoom button { width: 30px; height: 30px; border-radius: 8px; display: grid; place-items: center; color: var(--text); }
	.zoom button:hover:enabled { background: #ffffff1f; color: #fff; }
	.zoom button:disabled { opacity: .35; }
	.zoom span { padding: 1px 0; }

	.notice { position: absolute; inset: 0; z-index: 3; display: grid; place-content: center; justify-items: center; gap: 6px; text-align: center; background: #07080dd9; color: var(--secondary); font-size: 13px; line-height: 1.45; padding: 16px; }
	.notice.soft { background: #07080db3; }
	.notice > :global(svg) { width: 24px; height: 24px; color: var(--amber); margin-bottom: 2px; }
	.notice.soft > :global(svg) { color: var(--accent); }
	.notice strong { color: var(--heading); font-weight: 600; font-size: 14px; }
	.notice > span { max-width: 44ch; }
	.notice .acts, .notice > :global(.btn) { margin-top: 8px; }
	.notice .acts { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; }

	.controls { display: grid; grid-template-columns: auto auto minmax(0, 1fr) auto auto auto auto; gap: 4px 12px; align-items: center; padding: 10px 14px 12px; }
	.playbtn { grid-column: 1; width: 36px; height: 36px; border-radius: 50%; display: grid; place-items: center; background: var(--accent); color: #17162c; flex: none; }
	.playbtn:hover { background: #d9cfff; }
	.playbtn:active { transform: scale(.96); }
	.playbtn :global(svg) { width: 17px; height: 17px; fill: currentColor; stroke-width: 1.4; }
	.clock { grid-column: 2; font-size: 12.5px; color: var(--secondary); white-space: nowrap; min-width: 0; overflow: hidden; }
	.clock b { color: var(--heading); font-weight: 600; }
	.scrub { grid-column: 3; position: relative; height: 30px; cursor: pointer; touch-action: none; border-radius: 8px; }
	.scrub .track { position: absolute; left: 0; right: 0; top: 13px; height: 4px; border-radius: 2px; background: #2b3046; }
	.scrub .done { position: absolute; left: 0; top: 13px; height: 4px; border-radius: 2px; background: var(--violet); }
	.scrub .knob { position: absolute; top: 7px; width: 16px; height: 16px; margin-left: -8px; border-radius: 50%; background: #fff; box-shadow: 0 1px 4px #0009, 0 0 0 4px #b7a9ff00; transition: box-shadow .16s; }
	.scrub:hover .knob, .scrub:focus-visible .knob { box-shadow: 0 1px 4px #0009, 0 0 0 5px #b7a9ff33; }
	.scrub .mark { position: absolute; top: 8px; width: 2px; height: 14px; margin-left: -1px; background: var(--amber); border-radius: 1px; opacity: .9; }
	.controls .speed { grid-column: 4; min-width: 36px; padding-inline: 8px; }
	.controls .mute { grid-column: 5; }
	.controls .wide { grid-column: 6; }
	.controls .full { grid-column: 7; }

	.lane-label { grid-column: 1 / span 2; display: flex; align-items: center; gap: 7px; height: 22px; max-width: 170px; padding: 0 7px 0 5px; border-radius: 7px; font-size: 12px; color: var(--secondary); white-space: nowrap; overflow: hidden; text-align: left; }
	.lane-label span { overflow: hidden; text-overflow: ellipsis; }
	.lane-label i { width: 8px; height: 8px; border-radius: 3px; flex: none; }
	.lane-label:hover, .lane-label[data-lit] { background: var(--hover); color: var(--heading); }
	.lane-label[aria-pressed=true] { background: var(--selected); color: var(--accent); }
	.tl { grid-column: 3 / -1; position: relative; height: 22px; cursor: pointer; border-radius: 6px; }
	.tl::before { content: ''; position: absolute; left: 0; right: 0; top: 7px; height: 8px; border-radius: 4px; background: #161a28; }
	.tl:hover::before, .tl[data-lit]::before { background: #1f2538; }
	.tl i { position: absolute; top: 7px; height: 8px; border-radius: 4px; background: currentColor; min-width: 3px; }
	.tl[data-lit] i.bar { box-shadow: 0 0 0 1.5px #ffffff59; }
	.tl i.gap { top: 10px; height: 2px; border-radius: 0; background: repeating-linear-gradient(90deg, currentColor 0 2px, transparent 2px 5px); opacity: .75; min-width: 0; }
	.tl .now { position: absolute; top: 3px; bottom: 3px; width: 1px; background: #ffffff8c; }
	.more { grid-column: 1 / -1; font-size: 12px; color: var(--muted); padding-left: 5px; }

	.viewbar { grid-column: 1 / -1; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 6px; font-size: 12px; color: var(--muted); }
	.layers { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; min-width: 0; }
	.viewbar .sp { flex: 1; }
	.layers .toggle .tag { padding: 0 6px; }

	/* A touch screen of any width (a tablet): every control is 44 px, as on
	   a phone, in the wide layout. The narrow layout below comes after
	   this, so what it lays out differently stands there. Not on a screen
	   under 560 px high, which is a phone on its side with the player
	   expanded: there the picture keeps most of the screen. */
	@media (hover: none) and (pointer: coarse) and (min-height: 560px) {
		.playbtn { width: 44px; height: 44px; }
		.scrub { height: 44px; }
		.scrub .track, .scrub .done { top: 20px; }
		.scrub .knob { top: 14px; }
		.scrub .mark { top: 15px; }
		.lane-label, .tl { height: 44px; }
		.tl::before, .tl i { top: 18px; }
		.tl i.gap { top: 21px; }
		.tl .now { top: 10px; bottom: 10px; }
		.player .controls .toggle { height: 44px; }
		.player .controls .speed { min-width: 44px; }
		.player .controls .seg button { padding: 11px 16px; min-height: 44px; }
		.zoom button { width: 44px; height: 44px; }
	}

	/* A narrow player (a phone, a slim pane): play and the scrub bar, the
	   lanes, a row with the time, the speed and full screen, a row with the
	   view and Follow, and the layers in a row that scrolls sideways when
	   there are many. Controls are 44 px to the touch. */
	@container player (max-width: 559px) {
		.controls { grid-template-columns: auto minmax(0, 1fr) auto auto auto; gap: 4px 6px; padding: 10px 12px; }
		.playbtn { width: 44px; height: 44px; margin-right: 6px; }
		.scrub { grid-column: 2 / -1; height: 44px; }
		.scrub .track, .scrub .done { top: 20px; }
		.scrub .knob { top: 14px; }
		.scrub .mark { top: 15px; }
		.lane-label { grid-column: 1; order: 1; max-width: 118px; height: 44px; }
		.tl { grid-column: 2 / -1; order: 1; height: 44px; }
		.tl::before, .tl i { top: 18px; }
		.tl i.gap { top: 21px; }
		.tl .now { top: 10px; bottom: 10px; }
		.more { order: 1; }
		.clock { grid-column: 1 / span 2; order: 2; padding-left: 4px; }
		.player .controls .toggle { height: 44px; padding-inline: 11px 13px; }
		.player .controls .speed { grid-column: 3; order: 3; min-width: 44px; padding: 0; }
		.player .controls .mute { grid-column: 4; order: 4; width: 44px; padding: 0; }
		.player .controls .full { grid-column: 5; order: 5; width: 44px; padding: 0; }
		.viewbar { order: 6; margin-top: 0; gap: 6px; }
		.viewbar .sp { display: none; }
		.player .controls .seg { order: -2; flex-wrap: nowrap; }
		.player .controls .seg button { padding: 11px 16px; min-height: 44px; }
		.player .controls .follow { order: -1; }
		.layers { flex: 1 0 100%; flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; gap: 6px; }
		.layers::-webkit-scrollbar { display: none; }
		.zoom button { width: 44px; height: 44px; }
	}
</style>
