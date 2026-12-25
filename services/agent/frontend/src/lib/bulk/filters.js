/**
 * List filters that live in the page URL. A schema names each filter and
 * the values it may take. A filter at its default stays out of the URL, so
 * a plain link shows the plain list and a filtered link can be reloaded or
 * shared.
 *
 * No framework and no markup. Values are always strings, as form controls
 * and URLs hold them. '' means "no filter" unless the field has a default.
 *
 * @typedef {object} Field
 * @property {string} key                     The URL parameter name.
 * @property {'choice' | 'text' | 'date' | 'id'} kind
 * @property {readonly string[]} [values]     Allowed values of a choice.
 * @property {string} [fallback]              Default value. '' when omitted.
 * @property {number} [max]                   Longest text kept. 200 when omitted.
 *
 * @typedef {Record<string, string>} Values
 */

const ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

/** A real calendar day as YYYY-MM-DD. @param {string} value */
export function validDay(value) {
	const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value);
	if (!match) return false;
	const [year, month, day] = match.slice(1).map(Number);
	const date = new Date(Date.UTC(year, month - 1, day));
	return date.getUTCFullYear() === year && date.getUTCMonth() === month - 1 && date.getUTCDate() === day;
}

/** @param {Field} field @param {unknown} raw @returns {string} */
function clean(field, raw) {
	const fallback = field.fallback ?? '';
	if (typeof raw !== 'string') return fallback;
	const value = raw.trim();
	switch (field.kind) {
		case 'choice':
			return field.values?.includes(value) ? value : fallback;
		case 'date':
			return validDay(value) ? value : fallback;
		case 'id':
			return ID.test(value) ? value : fallback;
		default:
			return value.slice(0, field.max ?? 200) || fallback;
	}
}

/**
 * Every filter at its default.
 * @param {readonly Field[]} schema
 * @returns {Values}
 */
export function defaults(schema) {
	return Object.fromEntries(schema.map((field) => [field.key, field.fallback ?? '']));
}

/**
 * Read filters from a query string. A missing or invalid value becomes the
 * default, so an edited or stale link still opens a working list.
 * @param {readonly Field[]} schema
 * @param {URLSearchParams} params
 * @returns {Values}
 */
export function read(schema, params) {
	return Object.fromEntries(schema.map((field) => [field.key, clean(field, params.get(field.key))]));
}

/**
 * One filter changed, cleaned the same way as a value from the URL.
 * @param {readonly Field[]} schema
 * @param {Values} values
 * @param {string} key
 * @param {string} value
 * @returns {Values}
 */
export function change(schema, values, key, value) {
	const field = schema.find((item) => item.key === key);
	if (!field) return values;
	return { ...values, [key]: clean(field, value) };
}

/**
 * The query string for these filters. Parameters outside the schema are
 * kept as they are. Filters at their default are removed.
 * @param {readonly Field[]} schema
 * @param {Values} values
 * @param {URLSearchParams} [params]
 * @returns {URLSearchParams}
 */
export function write(schema, values, params = new URLSearchParams()) {
	const next = new URLSearchParams(params);
	for (const field of schema) {
		const value = clean(field, values[field.key]);
		if (value === (field.fallback ?? '')) next.delete(field.key);
		else next.set(field.key, value);
	}
	return next;
}

/**
 * The address of the same page with these filters, for a link or a history
 * entry. Parameters outside the schema are kept.
 * @param {readonly Field[]} schema
 * @param {Values} values
 * @param {{ pathname: string, searchParams: URLSearchParams }} url
 * @returns {string}
 */
export function href(schema, values, url) {
	const query = write(schema, values, url.searchParams).toString();
	return query ? `${url.pathname}?${query}` : url.pathname;
}

/**
 * The filters that narrow the list, for a "clear filters" control and its count.
 * @param {readonly Field[]} schema
 * @param {Values} values
 * @param {readonly string[]} [ignore]  Keys that shape the page without narrowing it, such as a page size.
 * @returns {string[]}
 */
export function active(schema, values, ignore = []) {
	return schema
		.filter((field) => !ignore.includes(field.key) && clean(field, values[field.key]) !== (field.fallback ?? ''))
		.map((field) => field.key);
}

/**
 * Whether two sets of filters ask for the same list.
 * @param {readonly Field[]} schema
 * @param {Values} first
 * @param {Values} second
 */
export function same(schema, first, second) {
	return write(schema, first).toString() === write(schema, second).toString();
}
