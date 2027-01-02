export type StudioTab = 'studio' | 'results' | 'evaluation';

export const BRAIN_ASSETS = {
  emblem3d: '/src/assets/images/brain_3d_emblem_1798401717845.jpg',
  banner3d: '/src/assets/images/brain_glass_hero_transparent.png',
  backdrop3d: '/src/assets/images/studio_3d_backdrop_1798402071857.jpg',
};

export interface MriSample {
  id: string;
  label: string;
  src: string;
}

export const MRI_SAMPLES: MriSample[] = [
  {
    id: 'lower',
    label: 'Inférieure',
    src: '/src/assets/images/mri_axial_lower_1798400160511.jpg',
  },
  {
    id: 'mid',
    label: 'Médiane',
    src: '/src/assets/images/mri_axial_mid_1798400160708.jpg',
  },
  {
    id: 'upper',
    label: 'Supérieure',
    src: '/src/assets/images/mri_axial_upper_1798400161695.jpg',
  },
];

export interface LossEpochRow {
  id: string;
  epoch: string;
  trainLoss: string;
  valLoss: string;
}

export const DEFAULT_LOSS_ROWS: LossEpochRow[] = [
  { id: 'ep1', epoch: 'Époque 1', trainLoss: '0.00224526', valLoss: '0.00173107' },
  { id: 'ep2', epoch: 'Époque 2', trainLoss: '0.00172757', valLoss: '0.00166238' },
  { id: 'ep3', epoch: 'Époque 3', trainLoss: '0.00168228', valLoss: '0.00162845' },
];

export const INN_TRAINING_CONFIG = [
  { param: 'Époques', value: '3' },
  { param: 'Batch size', value: '4' },
  { param: 'Optimiseur', value: 'Adam' },
  { param: 'Learning rate', value: '0,001' },
  { param: 'Fonction de perte', value: 'MSE' },
  { param: 'Répartition', value: '70 % / 15 % / 15 %' },
];

export const INN_TEST_LOSS = '0,00163770';

export const INN_TEST_SUMMARY = {
  imagesTested: '6 248',
  identical: '6 248',
  accuracy: '100,00 %',
  maxDiff: '0.0',
  diffBits: '0',
  params: '13 896',
  checkpointSize: '59 677 o (58,28 Ko)',
  originalSize: '409,47 Mo',
  originalBytes: '409 468 928 o',
  lzmaSize: '204,92 Mo',
  lzmaBytes: '204 923 880 o',
  lzmaReduction: '49,95 %',
  lzmaRatio: '1,998:1',
  lzmaWithModelSize: '204,98 Mo',
  lzmaWithModelBytes: '204 983 557 o',
  lzmaWithModelReduction: '49,94 %',
  lzmaWithModelRatio: '1,998:1',
  lzmaEncodeTime: '192,52 s',
  lzmaDecodeTime: '21,28 s',
  zipClassicSize: '211,23 Mo',
  zipClassicReduction: '48,41 %',
  zipClassicRatio: '1,939:1',
  zipClassicEncodeTime: '15,45 s',
  zipClassicDecodeTime: '1,96 s',
  innZipSize: '226,72 Mo',
  innZipReduction: '44,63 %',
  innZipRatio: '1,806:1',
};

export interface InnStreamStat {
  id: string;
  stream: string;
  label: string;
  rawMb: number;
  lzmaMb: number;
  reductionPct: number;
  timeSec: number;
}

export const INN_LZMA_STREAMS: InnStreamStat[] = [
  { id: 'a1', stream: 'A_byte_1.dat', label: 'A (octet 1)', rawMb: 51.18, lzmaMb: 29.97, reductionPct: 41.45, timeSec: 22.34 },
  { id: 'a2', stream: 'A_byte_2.dat', label: 'A (octet 2)', rawMb: 51.18, lzmaMb: 30.04, reductionPct: 41.31, timeSec: 21.63 },
  { id: 'a3', stream: 'A_byte_3.dat', label: 'A (octet 3)', rawMb: 51.18, lzmaMb: 29.17, reductionPct: 43.02, timeSec: 16.14 },
  { id: 'a4', stream: 'A_byte_4.dat', label: 'A (octet 4 · MSB)', rawMb: 51.18, lzmaMb: 5.04, reductionPct: 90.16, timeSec: 36.06 },
  { id: 'res', stream: 'residual_30bits.dat', label: 'Résidu (30 bits)', rawMb: 191.94, lzmaMb: 110.71, reductionPct: 42.32, timeSec: 90.16 },
];

export const UINT32_GLOBAL_PROOF = {
  images: '128 432',
  identical: '128 432',
  different: '0',
  accuracy: '100 %',
  maxError: '0',
  originalSize: '8,433 Go',
  compressedSize: '4,442 Go',
  reductionPct: '47,33 %',
  ratio: '1,899:1',
  originalGo: 8.433,
  compressedGo: 4.442,
};

export interface ModelResultRow {
  id: string;
  name: string;
  imagesTested: string;
  originalSize: string;
  compressedSize: string;
  reductionPct: string;
  ratio: string;
  maxDiff: string;
  modelIncluded: 'Oui' | 'Non' | 'N/A';
}

export const DEFAULT_MODEL_RESULTS: ModelResultRow[] = [
  {
    id: 'inn-lzma',
    name: 'INN + 30 bits + LZMA (données)',
    imagesTested: '6 248',
    originalSize: '409 468 928 o',
    compressedSize: '204 923 880 o',
    reductionPct: '49,95 %',
    ratio: '1,998:1',
    maxDiff: '0.0',
    modelIncluded: 'Non',
  },
  {
    id: 'inn-lzma-model',
    name: 'INN + 30 bits + LZMA (+ modèle)',
    imagesTested: '6 248',
    originalSize: '409 468 928 o',
    compressedSize: '204 983 557 o',
    reductionPct: '49,94 %',
    ratio: '1,998:1',
    maxDiff: '0.0',
    modelIncluded: 'Oui',
  },
  {
    id: 'zip-classic',
    name: 'ZIP classique (zlib-9)',
    imagesTested: '6 248',
    originalSize: '409 468 928 o',
    compressedSize: '211 226 597 o',
    reductionPct: '48,41 %',
    ratio: '1,939:1',
    maxDiff: '0',
    modelIncluded: 'N/A',
  },
  {
    id: 'inn-zip',
    name: 'INN + ZIP (zlib-9)',
    imagesTested: '6 248',
    originalSize: '409 468 928 o',
    compressedSize: '226 721 632 o',
    reductionPct: '44,63 %',
    ratio: '1,806:1',
    maxDiff: '0.0',
    modelIncluded: 'Oui',
  },
  {
    id: 'uint32',
    name: 'Test global UINT32',
    imagesTested: '128 432',
    originalSize: '8,433 Go',
    compressedSize: '4,442 Go',
    reductionPct: '47,33 %',
    ratio: '1,899:1',
    maxDiff: '0',
    modelIncluded: 'N/A',
  },
];

export interface EvalRow {
  id: string;
  method: string;
  category: string;
  reductionPct: string;
  ratio: string;
  psnrFull: string;
  psnrBrain: string;
  ssimFull: string;
  ssimBrain: string;
  maxDiff: string;
}

export const DEFAULT_EVAL_ROWS: EvalRow[] = [
  {
    id: 'inn-eval',
    method: 'INN + 30 bits + LZMA',
    category: 'Auto-encodeur inversible (6 248 test)',
    reductionPct: '49.95',
    ratio: '2.00',
    psnrFull: '∞',
    psnrBrain: '∞',
    ssimFull: '1.0000',
    ssimBrain: '1.0000',
    maxDiff: '0',
  },
  {
    id: 'zip-eval',
    method: 'ZIP classique (zlib-9)',
    category: 'Sans perte générique (6 248 test)',
    reductionPct: '48.41',
    ratio: '1.94',
    psnrFull: '∞',
    psnrBrain: '∞',
    ssimFull: '1.0000',
    ssimBrain: '1.0000',
    maxDiff: '0',
  },
  {
    id: 'jp2-eval',
    method: 'JPEG2000 Lossless',
    category: 'Standard médical float32 (Studio)',
    reductionPct: '',
    ratio: '',
    psnrFull: '',
    psnrBrain: '',
    ssimFull: '',
    ssimBrain: '',
    maxDiff: '',
  },
];

export type ParsedEvalPatch = Partial<Omit<EvalRow, 'id'>> & { id: EvalRow['id'] };

export const EVAL_CHECKLIST = [
  { id: 'ec1', label: 'Utiliser le même jeu de test (slices_splits.csv · 6 248 coupes) pour chaque méthode.' },
  { id: 'ec2', label: 'Vérifier l’identité bit-à-bit (0 bit différent, max diff = 0.0) après décompression LZMA + INN.' },
  { id: 'ec3', label: 'Calculer PSNR et SSIM sur l’image entière ET sur le masque cerveau (img > 0.05).' },
  { id: 'ec4', label: 'Préciser l’inclusion des poids .pth (59 677 o : 49,95 % sans modèle vs 49,94 % modèle inclus).' },
  { id: 'ec5', label: 'Comparer INN + 30 bits + LZMA avec ZIP classique (48,41 %) et INN + ZIP (44,63 %).' },
];


