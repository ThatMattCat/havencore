// Camera notifications: the stored settings, what is being changed on the
// page, the recent decisions and the last replay. The routes are the agent's
// own (/api/camera-notify), not the camera worker's: the worker never
// notifies. What is changed belongs to the page until "Save settings".
import { ApiError } from './api.js';
import { same } from './notify.js';

const API = '/api/camera-notify';
const HEAD = { 'X-HavenCore-Dashboard': 'camera-notify' };

async function ask(path = '', method = 'GET', body) {
	let res;
	try {
		res = await fetch(API + path, {
			method,
			headers: body ? { ...HEAD, 'Content-Type': 'application/json' } : HEAD,
			...(body ? { body: JSON.stringify(body) } : {})
		});
	} catch {
		throw new ApiError('the dashboard could not reach the agent', 0);
	}
	const data = await res.json().catch(() => null);
	if (!res.ok) throw new ApiError(typeof data?.detail === 'string' ? data.detail : `Request failed (${res.status})`, res.status);
	return data;
}

const copy = (value) => JSON.parse(JSON.stringify(value));

class Notify {
	from = $state.raw(null); // what the agent answered: settings, mode, phones, cameras, replay
	draft = $state(null); // the settings as changed on the page
	phase = $state(''); // '', 'loading', 'failed', 'saving'
	conflict = $state(false);
	decisions = $state.raw([]);
	days = $state.raw([]);
	everything = $state(false); // also list events whose level simply does not notify
	replayed = $state(false); // the list shows the last replay
	targets = $state.raw(null); // speakers and displays an announcement can go to
	busy = $state(''); // 'switch', 'replay', 'test:phone', 'test:speaker'

	get dirty() {
		return !!this.from && !!this.draft && !same(this.draft, this.from.settings);
	}

	get on() {
		return this.from?.settings.enabled === true;
	}

	#take(found) {
		const keep = this.dirty;
		this.from = found;
		if (!keep) this.draft = copy(found.settings);
		this.conflict = false;
	}

	/** Read the stored settings. What was changed and not saved stays, unless `discard`. */
	async load(discard = false) {
		if (this.phase === 'loading' || this.phase === 'saving') return;
		const first = !this.from;
		if (first) this.phase = 'loading';
		try {
			const found = await ask();
			// An answer that is not the settings is no answer: nothing is assumed.
			if (!found?.settings?.phone || !found.settings.speaker) throw new Error('not the settings');
			if (discard) this.draft = null;
			this.#take(found);
			if (first) this.phase = '';
			this.list();
			this.speakers();
		} catch {
			if (first) this.phase = 'failed';
		}
	}

	/** The decisions and the counts per day. Failing leaves the list as it was. */
	async list() {
		try {
			const found = await ask(`/decisions?limit=40${this.everything ? '&everything=true' : ''}${this.replayed ? '&replay=true' : ''}`);
			this.decisions = found.decisions ?? [];
			this.days = found.days ?? [];
		} catch { /* shown as it was */ }
	}

	/** Where an announcement can go: Music Assistant speakers and displays that take announcements. */
	async speakers() {
		try {
			const res = await fetch('/api/tts/players');
			const found = res.ok ? await res.json() : null;
			const players = (found?.players ?? []).map((row) => (typeof row === 'string' ? { name: row } : row)).filter((row) => row?.name);
			// Paired displays that hold "Assistant announcements" come with the settings.
			const displays = (this.from?.displays ?? []).filter((row) => !players.some((player) => player.name === row.name)).map((row) => ({ ...row, display: true }));
			this.targets = [...players, ...displays];
		} catch {
			this.targets = this.targets ?? [];
		}
	}

	async #store(settings) {
		const found = await ask('/settings', 'PUT', settings);
		this.from = { ...this.from, settings: found.settings, mode: found.mode };
		return found;
	}

	/** Store what is on the page. The master switch is not part of it. Throws with the reason. */
	async save() {
		this.phase = 'saving';
		try {
			await this.#store({ ...copy(this.draft), enabled: this.from.settings.enabled, revision: this.from.settings.revision });
			this.draft = copy(this.from.settings);
			this.conflict = false;
		} catch (error) {
			if (error instanceof ApiError && error.status === 409) this.conflict = true;
			throw error;
		} finally {
			this.phase = '';
		}
	}

	/** Turn the master switch on or off. Nothing else is saved with it. */
	async turn(on) {
		this.busy = 'switch';
		try {
			await this.#store({ ...copy(this.from.settings), enabled: on });
			if (!this.dirty) this.draft = copy(this.from.settings);
			else this.draft = { ...this.draft, enabled: on, revision: this.from.settings.revision };
		} catch (error) {
			if (error instanceof ApiError && error.status === 409) this.conflict = true;
			throw error;
		} finally {
			this.busy = '';
		}
	}

	/** Go over the stored events of the last days in shadow. Sends nothing. */
	async replay(days) {
		this.busy = 'replay';
		try {
			const found = await ask('/replay', 'POST', { days });
			this.from = { ...this.from, replay: found };
			this.replayed = true;
			await this.list();
			return found;
		} finally {
			this.busy = '';
		}
	}

	/** Deliver one labelled test on a channel, now. Only a press of the button calls this. */
	async test(channel) {
		this.busy = `test:${channel}`;
		try {
			const found = await ask('/test', 'POST', { channel });
			this.list();
			return found;
		} finally {
			this.busy = '';
		}
	}
}

export const notify = new Notify();

/** What was decided for one event, or null: for the mark beside its verdict. */
export async function decisionOf(id) {
	try {
		const found = await ask(`/events?ids=${encodeURIComponent(id)}`);
		return found?.events?.[id] ?? null;
	} catch {
		return null;
	}
}
