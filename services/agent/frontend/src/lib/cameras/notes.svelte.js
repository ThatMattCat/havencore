// The household notes: what the worker has stored and what is being typed.
// What is typed belongs to the page until "Save notes". Reading the notes
// again never replaces text that differs from the stored one, and the text
// survives a visit to another Cameras view.
import { ApiError, get, send } from './api.js';

class Notes {
	from = $state.raw(null); // the stored notes the typed text started from
	global = $state('');
	cameras = $state({});
	phase = $state(''); // '', 'loading', 'failed', 'saving'
	conflict = $state(false); // a save was refused: the notes were changed elsewhere
	savedAt = $state(0);

	get dirty() {
		const from = this.from;
		if (!from) return false;
		return this.global !== from.global || from.camera_ids.some((id) => (this.cameras[id] ?? '') !== (from.cameras[id] ?? ''));
	}

	#take(found) {
		this.from = found;
		this.global = found.global ?? '';
		this.cameras = Object.fromEntries(found.camera_ids.map((id) => [id, found.cameras[id] ?? '']));
		this.conflict = false;
	}

	/** Read the stored notes. Typed text that was not saved stays, unless `discard`. */
	async load(discard = false) {
		if (this.phase === 'loading' || this.phase === 'saving') return;
		const first = !this.from;
		if (first) this.phase = 'loading';
		try {
			const found = await get('notes');
			if (discard || !this.dirty) this.#take(found);
			if (first) this.phase = '';
		} catch {
			if (first) this.phase = 'failed';
		}
	}

	/** Store what is typed. Throws with the worker's reason. */
	async save() {
		this.phase = 'saving';
		try {
			this.#take(await send('notes', { revision: this.from.revision, global: this.global, cameras: { ...this.cameras } }, 'PUT'));
			this.savedAt = Date.now();
		} catch (error) {
			if (error instanceof ApiError && error.status === 409) this.conflict = true;
			throw error;
		} finally {
			this.phase = '';
		}
	}
}

export const notes = new Notes();
