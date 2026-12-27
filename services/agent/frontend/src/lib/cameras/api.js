// The dashboard's client for the camera worker, through the agent's relay
// at /api/camera-events. Every call throws on an HTTP error, with the
// worker's reason as the message and the status beside it.

export const API = '/api/camera-events';
const PEOPLE = '/api/face/people';

export class ApiError extends Error {
	/** @param {string} message @param {number} status 0 when the request never arrived */
	constructor(message, status) {
		super(message);
		this.status = status;
	}
}

async function request(url, method = 'GET', body) {
	let res;
	try {
		res = await fetch(url, {
			method,
			...(body ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {})
		});
	} catch {
		throw new ApiError('the dashboard could not reach the camera worker', 0);
	}
	const data = await res.json().catch(() => null);
	if (!res.ok) {
		const detail = data?.detail;
		throw new ApiError(
			typeof detail === 'string' ? detail
				: Array.isArray(detail) ? detail.map((d) => d.msg).join('; ')
				: `Request failed (${res.status})`,
			res.status
		);
	}
	return data;
}

/** Read from the worker: `get('events?limit=100')`. */
export const get = (path) => request(`${API}/${path}`);

/** Change something in the worker: `send('events/<id>/retag')`, `send('notes', body, 'PUT')`. */
export const send = (path, body, method = 'POST') => request(`${API}/${path}`, method, body);

/** The enrolled people of the face service, for "Who is this?". */
export const people = {
	list: () => request(PEOPLE),
	create: (name) => request(PEOPLE, 'POST', { name })
};

/** Addresses of pictures and clips. */
export const media = {
	thumb: (id) => `${API}/events/${id}/thumb.jpg`,
	/**
	 * A list row's small picture: the crop around the subject that matters,
	 * or the whole view when there is none. Its address names one version, so
	 * the browser keeps it. A row without `thumbs` gets the first picture.
	 * @param {{ id: string, thumbs?: { v: string } }} event @param {1 | 2} [size] 2 for a dense screen
	 */
	small: (event, size = 1) => event.thumbs?.v
		? `${API}/events/${event.id}/thumb.jpg?kind=subject&size=${size}&v=${event.thumbs.v}`
		: `${API}/events/${event.id}/thumb.jpg`,
	video: (id) => `${API}/events/${id}/video.mp4`,
	original: (id) => `${API}/events/${id}/clear/0.mp4`,
	face: (id, file) => `${API}/events/${id}/faces/${file}.jpg`,
	/** A camera's newest picture, at one address: ask with If-None-Match and an unchanged picture answers 304. */
	newest: (camera) => `${API}/live.jpg?camera=${encodeURIComponent(camera)}`,
	live: (camera, tick, boxes = true) => `${API}/live.jpg?camera=${camera}${boxes ? '' : '&boxes=false'}&t=${tick}`,
	/** A sound test capture's clip with its sound, and the picture at its first detection. */
	heardClip: (id) => `${API}/sound/captures/${id}/clip.mp4`,
	heardThumb: (id) => `${API}/sound/captures/${id}/thumb.jpg`
};

/** Why an event did not open, from the worker's answer. Completes "This event …". */
export const whyNot = (error) =>
	error?.status === 404 ? 'no longer exists. It was deleted, or removed to make room'
		: error?.status === 503 ? 'is stored on the share, which is unavailable. It can be opened when the share is back'
		: 'could not be read from the camera worker';
