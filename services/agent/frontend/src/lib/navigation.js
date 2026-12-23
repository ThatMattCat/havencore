import {
	LayoutDashboard, MessagesSquare, History, FlaskConical, Cpu, UsersRound, Cctv, Activity,
	Brain, Zap, ChartNoAxesCombined, ShieldCheck, Settings2, AudioLines, Mic,
	Image, ScanEye, ScanFace, UserRoundSearch
} from '$lib/icons';

export const groups = [
	{ title: 'Workspace', items: [
		{ href: '/', label: 'Dashboard', icon: LayoutDashboard, keywords: 'home overview status' },
		{ href: '/chat', label: 'Chat', icon: MessagesSquare, keywords: 'ask selene assistant' },
		{ href: '/history', label: 'History', icon: History, keywords: 'conversations resume' },
		{ href: '/playgrounds', label: 'Playgrounds', icon: FlaskConical, keywords: 'create' }
	] },
	{ title: 'Home', items: [
		{ href: '/devices', label: 'Devices', icon: Cpu, keywords: 'home assistant lights sensors scenes entities' },
		{ href: '/people', label: 'People', icon: UsersRound, keywords: 'faces profiles' },
		{ href: '/cameras', label: 'Cameras', icon: Cctv, keywords: 'home assistant discovery stills snapshots locations zones health calibration sensitivity delay setup profiles pause sound streams retention rules recipients quiet hours alerts' },
		{ href: '/activity', label: 'Camera visits', icon: Activity, keywords: 'activity camera visits timeline recordings clips sound' },
		{ href: '/autonomy', label: 'Autonomy', icon: Zap, keywords: 'automations reminders routines agenda speak speakers' },
		{ href: '/memory', label: 'Memory', icon: Brain, keywords: 'memories proposals' }
	] },
	{ title: 'Administration', items: [
		{ href: '/metrics', label: 'Metrics', icon: ChartNoAxesCombined, keywords: 'activity usage performance' },
		{ href: '/permissions', label: 'Permissions', icon: ShieldCheck, keywords: 'roles pair phone kiosk' },
		{ href: '/system', label: 'System', icon: Settings2, keywords: 'settings health logs model provider tools servers' }
	] }
];

export const destinations = [
	...groups.flatMap(group => group.items),
	{ href: '/playgrounds/comfy', label: 'Image generation', icon: Image, keywords: 'create comfy enhance' },
	{ href: '/playgrounds/tts', label: 'Text to speech', icon: AudioLines, keywords: 'voices tts' },
	{ href: '/playgrounds/stt', label: 'Speech to text', icon: Mic, keywords: 'transcribe stt' },
	{ href: '/playgrounds/vision', label: 'Vision', icon: ScanEye, keywords: 'images' },
	{ href: '/people/detections', label: 'Face events', icon: ScanFace, keywords: 'camera activity faces detections' },
	{ href: '/people/unknowns', label: 'Needs review', icon: UserRoundSearch, keywords: 'faces unknowns' }
];
