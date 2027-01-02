import { getApp, getApps, initializeApp } from 'firebase/app';
import {
  getAuth,
  GoogleAuthProvider,
  onAuthStateChanged,
  signInWithPopup,
  User,
} from 'firebase/auth';
import firebaseConfig from '../../firebase-applet-config.json';
import { EvalRow, ParsedEvalPatch } from '../data/projectData';

export type { ParsedEvalPatch };

export const SCOPES = ['https://www.googleapis.com/auth/drive.readonly'];

const app = getApps().length > 0 ? getApp() : initializeApp(firebaseConfig);
const auth = getAuth(app);

const provider = new GoogleAuthProvider();
SCOPES.forEach((scope) => provider.addScope(scope));

let isSigningIn = false;
let cachedAccessToken: string | null = null;

export const initAuth = (
  onAuthSuccess?: (user: User, token: string) => void,
  onAuthFailure?: () => void
) => {
  return onAuthStateChanged(auth, (user: User | null) => {
    if (user) {
      if (cachedAccessToken) {
        if (onAuthSuccess) onAuthSuccess(user, cachedAccessToken);
      } else if (!isSigningIn) {
        cachedAccessToken = null;
        if (onAuthFailure) onAuthFailure();
      }
    } else {
      cachedAccessToken = null;
      if (onAuthFailure) onAuthFailure();
    }
  });
};

export const googleSignIn = async (): Promise<{ user: User; accessToken: string }> => {
  isSigningIn = true;
  try {
    const result = await signInWithPopup(auth, provider);
    const credential = GoogleAuthProvider.credentialFromResult(result);
    if (!credential?.accessToken) {
      throw new Error("Impossible d'obtenir le jeton d'accès Google Drive.");
    }
    cachedAccessToken = credential.accessToken;
    return { user: result.user, accessToken: cachedAccessToken };
  } finally {
    isSigningIn = false;
  }
};

export const getAccessToken = (): string | null => cachedAccessToken;

export const logout = async (): Promise<void> => {
  await auth.signOut();
  cachedAccessToken = null;
};

export interface DriveFileItem {
  id: string;
  name: string;
  mimeType: string;
  size?: string;
  modifiedTime?: string;
  webViewLink?: string;
  parents?: string[];
  shared?: boolean;
  owners?: { displayName?: string; emailAddress?: string }[];
}

export interface DriveListResult {
  files: DriveFileItem[];
  nextPageToken?: string;
}

export class DriveAuthError extends Error {
  constructor(message = 'Session Google Drive expirée. Veuillez vous reconnecter.') {
    super(message);
    this.name = 'DriveAuthError';
  }
}

export const FOLDER_MIME = 'application/vnd.google-apps.folder';
export const GOOGLE_DOC_MIME = 'application/vnd.google-apps.document';
export const GOOGLE_SHEET_MIME = 'application/vnd.google-apps.spreadsheet';
export const GOOGLE_SLIDES_MIME = 'application/vnd.google-apps.presentation';

function escapeDriveQueryValue(val: string): string {
  return val.replace(/\\/g, '\\\\').replace(/'/g, "\\'");
}

export async function listDriveFiles(
  accessToken: string,
  options: {
    folderId?: string | null;
    sharedOnly?: boolean;
    searchQuery?: string;
    extensionFilter?: 'eval' | 'notebook' | 'npy' | null;
    pageToken?: string;
  } = {}
): Promise<DriveListResult> {
  const clauses: string[] = ['trashed = false'];
  const trimmedSearch = options.searchQuery?.trim();

  if (trimmedSearch) {
    clauses.push(`name contains '${escapeDriveQueryValue(trimmedSearch)}'`);
  } else if (options.extensionFilter === 'eval') {
    clauses.push(
      "(name contains '.csv' or name contains '.json' or name contains '.txt' or mimeType = 'application/vnd.google-apps.spreadsheet' or mimeType = 'application/vnd.google-apps.document')"
    );
  } else if (options.extensionFilter === 'notebook') {
    clauses.push("(name contains '.ipynb' or name contains '.py')");
  } else if (options.extensionFilter === 'npy') {
    clauses.push("(name contains '.npy' or name contains '.tar' or mimeType contains 'image/')");
  } else if (options.folderId) {
    clauses.push(`'${escapeDriveQueryValue(options.folderId)}' in parents`);
  } else if (options.sharedOnly) {
    clauses.push('sharedWithMe = true');
  } else {
    clauses.push("'root' in parents");
  }

  const params = new URLSearchParams({
    q: clauses.join(' and '),
    pageSize: '60',
    fields:
      'nextPageToken,files(id,name,mimeType,size,modifiedTime,webViewLink,parents,shared,owners(displayName,emailAddress))',
    orderBy: 'folder,modifiedTime desc',
    includeItemsFromAllDrives: 'true',
    supportsAllDrives: 'true',
  });
  if (options.pageToken) {
    params.set('pageToken', options.pageToken);
  }

  const res = await fetch(`https://www.googleapis.com/drive/v3/files?${params.toString()}`, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });

  if (res.status === 401) {
    cachedAccessToken = null;
    throw new DriveAuthError();
  }
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`Erreur Google Drive (${res.status})${errText ? ` : ${errText.slice(0, 140)}` : ''}`);
  }

  return (await res.json()) as DriveListResult;
}

export function isTextReadableFile(file: DriveFileItem): boolean {
  const lower = file.name.toLowerCase();
  if (
    file.mimeType === GOOGLE_DOC_MIME ||
    file.mimeType === GOOGLE_SHEET_MIME ||
    file.mimeType === GOOGLE_SLIDES_MIME
  ) {
    return true;
  }
  if (file.mimeType.startsWith('text/')) return true;
  return (
    lower.endsWith('.csv') ||
    lower.endsWith('.json') ||
    lower.endsWith('.txt') ||
    lower.endsWith('.ipynb') ||
    lower.endsWith('.py') ||
    lower.endsWith('.md') ||
    lower.endsWith('.log')
  );
}

export function isStudioLoadableFile(file: DriveFileItem): boolean {
  const lower = file.name.toLowerCase();
  return (
    lower.endsWith('.npy') ||
    lower.endsWith('.png') ||
    lower.endsWith('.jpg') ||
    lower.endsWith('.jpeg') ||
    lower.endsWith('.webp') ||
    file.mimeType === 'image/png' ||
    file.mimeType === 'image/jpeg' ||
    file.mimeType === 'image/webp'
  );
}

export async function readDriveTextFile(
  accessToken: string,
  file: DriveFileItem
): Promise<string> {
  let url = `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(file.id)}?alt=media&supportsAllDrives=true`;
  if (file.mimeType === GOOGLE_SHEET_MIME) {
    url = `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(file.id)}/export?mimeType=text/csv`;
  } else if (file.mimeType === GOOGLE_DOC_MIME || file.mimeType === GOOGLE_SLIDES_MIME) {
    url = `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(file.id)}/export?mimeType=text/plain`;
  }

  const res = await fetch(url, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });

  if (res.status === 401) {
    cachedAccessToken = null;
    throw new DriveAuthError();
  }
  if (!res.ok) {
    throw new Error(`Impossible de lire le fichier (${res.status}).`);
  }
  return await res.text();
}

export async function downloadDriveFileAsFile(
  accessToken: string,
  file: DriveFileItem
): Promise<File> {
  const url = `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(file.id)}?alt=media&supportsAllDrives=true`;
  const res = await fetch(url, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });

  if (res.status === 401) {
    cachedAccessToken = null;
    throw new DriveAuthError();
  }
  if (!res.ok) {
    throw new Error(`Impossible de télécharger le fichier (${res.status}).`);
  }
  const blob = await res.blob();
  const mime =
    file.name.toLowerCase().endsWith('.npy')
      ? 'application/octet-stream'
      : blob.type || file.mimeType || 'application/octet-stream';
  return new File([blob], file.name, { type: mime });
}

export function formatDriveSize(sizeStr?: string): string {
  if (!sizeStr) return '—';
  const n = Number(sizeStr);
  if (!Number.isFinite(n) || n < 0) return '—';
  if (n < 1024) return `${n} o`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1).replace('.', ',')} Ko`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1).replace('.', ',')} Mo`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2).replace('.', ',')} Go`;
}

function matchMethodId(rawName: string): EvalRow['id'] | null {
  const s = rawName.toLowerCase();
  if (s.includes('jpeg2000') || s.includes('jpeg 2000') || s.includes('jp2')) return 'jp2-eval';
  if (s.includes('inn') || s.includes('lzma') || s.includes('modèle') || s.includes('modele')) {
    return 'inn-eval';
  }
  if (s.includes('zip') || s.includes('deflate') || s.includes('zlib')) return 'zip-eval';
  return null;
}

function normalizeCellValue(val: unknown): string {
  if (val === null || val === undefined) return '';
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) return '∞';
    return String(val);
  }
  const s = String(val).trim();
  if (s.toLowerCase() === 'inf' || s.toLowerCase() === 'infinity') return '∞';
  return s;
}

function pickField(obj: Record<string, unknown>, keys: string[]): string | undefined {
  const lowerMap = new Map<string, unknown>();
  Object.entries(obj).forEach(([k, v]) => lowerMap.set(k.toLowerCase().replace(/[\s_-]+/g, ''), v));
  for (const key of keys) {
    const norm = key.toLowerCase().replace(/[\s_-]+/g, '');
    if (lowerMap.has(norm)) {
      const val = normalizeCellValue(lowerMap.get(norm));
      if (val !== '') return val;
    }
  }
  return undefined;
}

function extractPatchFromObject(id: EvalRow['id'], obj: Record<string, unknown>): ParsedEvalPatch | null {
  const patch: ParsedEvalPatch = { id };
  const reductionPct = pickField(obj, ['reductionPct', 'reduction', 'reduction(%)', 'gain', 'taux']);
  const ratio = pickField(obj, ['ratio', 'rapport', 'compressionRatio']);
  const psnrFull = pickField(obj, ['psnrFull', 'psnrEntier', 'psnrGlobal', 'psnr']);
  const psnrBrain = pickField(obj, ['psnrBrain', 'psnrCerveau', 'psnrMask']);
  const ssimFull = pickField(obj, ['ssimFull', 'ssimEntier', 'ssimGlobal', 'ssim']);
  const ssimBrain = pickField(obj, ['ssimBrain', 'ssimCerveau', 'ssimMask']);
  const maxDiff = pickField(obj, ['maxDiff', 'diffMax', 'maxError', 'erreurMax']);

  if (reductionPct) patch.reductionPct = reductionPct.replace('%', '').trim();
  if (ratio) patch.ratio = ratio.replace(':1', '').trim();
  if (psnrFull) patch.psnrFull = psnrFull.replace(/dB/i, '').trim();
  if (psnrBrain) patch.psnrBrain = psnrBrain.replace(/dB/i, '').trim();
  if (ssimFull) patch.ssimFull = ssimFull;
  if (ssimBrain) patch.ssimBrain = ssimBrain;
  if (maxDiff) patch.maxDiff = maxDiff;

  const hasData =
    patch.reductionPct ||
    patch.ratio ||
    patch.psnrFull ||
    patch.psnrBrain ||
    patch.ssimFull ||
    patch.ssimBrain ||
    patch.maxDiff;
  return hasData ? patch : null;
}

export function parseEvalMetricsFromText(fileName: string, content: string): ParsedEvalPatch[] {
  const lower = fileName.toLowerCase();
  const byId = new Map<EvalRow['id'], ParsedEvalPatch>();

  if (lower.endsWith('.json')) {
    try {
      const parsed = JSON.parse(content) as unknown;
      if (Array.isArray(parsed)) {
        for (const item of parsed) {
          if (item && typeof item === 'object') {
            const obj = item as Record<string, unknown>;
            const name = String(obj.method ?? obj.methode ?? obj.name ?? obj.id ?? '');
            const id = matchMethodId(name);
            if (!id) continue;
            const patch = extractPatchFromObject(id, obj);
            if (patch) byId.set(id, { ...byId.get(id), ...patch });
          }
        }
      } else if (parsed && typeof parsed === 'object') {
        const root = parsed as Record<string, unknown>;
        for (const [k, v] of Object.entries(root)) {
          const id = matchMethodId(k);
          if (id && v && typeof v === 'object' && !Array.isArray(v)) {
            const patch = extractPatchFromObject(id, v as Record<string, unknown>);
            if (patch) byId.set(id, { ...byId.get(id), ...patch });
          }
        }
      }
    } catch {
      return [];
    }
    return Array.from(byId.values());
  }

  if (lower.endsWith('.csv') || content.includes(';') || content.includes(',')) {
    const lines = content
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    if (lines.length >= 2) {
      const sep = lines[0].includes(';') ? ';' : ',';
      const headers = lines[0].split(sep).map((h) => h.replace(/^"|"$/g, '').trim());
      if (headers.length >= 3) {
        for (const line of lines.slice(1)) {
          const cols = line.split(sep).map((c) => c.replace(/^"|"$/g, '').trim());
          const rowObj: Record<string, unknown> = {};
          headers.forEach((h, idx) => {
            rowObj[h] = cols[idx] ?? '';
          });
          const id = matchMethodId(cols[0] ?? '');
          if (!id) continue;
          const patch = extractPatchFromObject(id, rowObj);
          if (patch) byId.set(id, { ...byId.get(id), ...patch });
        }
      }
    }
  }

  return Array.from(byId.values());
}
