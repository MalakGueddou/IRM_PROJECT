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

export const INN_TEST_LOSS = '0,00168062';

export const ZEROMASK_ARCH_LAYERS = [
  { layer: 'Entrée', op: '8 canaux (PixelUnshuffle ×2)' },
  { layer: 'Conv2D 1', op: '8 → 32 canaux' },
  { layer: 'Activation', op: 'ReLU' },
  { layer: 'Conv2D 2', op: '32 → 32 canaux' },
  { layer: 'Activation', op: 'ReLU' },
  { layer: 'Conv2D 3', op: '32 → 8 canaux (masque prédit)' },
];

export const ZEROMASK_META = {
  params: '11 848',
  modelSize: '0,048 MB',
  imagesEvaluated: '6 248',
  identical: '6 248 / 6 248',
  originalSize: '390,50 MB',
  compressedDataOnly: '203,156 MB',
  compressedWithModel: '203,204 MB',
  reductionWithModel: '47,96 %',
  encodeTime: '74,44 s',
  decodeTime: '81,97 s',
  maxError: '0',
  meanError: '0',
};

export interface AblationMethodItem {
  id: string;
  label: string;
  bytes: number;
  deltaPct: number;
  deltaLabel: string;
  note: string;
}

export const ABLATION_META = {
  images: '6 177',
  batches: '49',
};

export const ABLATION_RESULTS: AblationMethodItem[] = [
  {
    id: 'baseline',
    label: 'Baseline',
    bytes: 211_338_028,
    deltaPct: 0,
    deltaLabel: 'Référence',
    note: 'Compression directe sans prédiction CNN',
  },
  {
    id: 'cnn-only',
    label: 'CNN seule',
    bytes: 224_412_230,
    deltaPct: 6.19,
    deltaLabel: '+6,19 %',
    note: 'Plus volumineux sans masque de correction',
  },
  {
    id: 'cnn-corrected',
    label: 'CNN corrigé',
    bytes: 210_280_961,
    deltaPct: -0.5,
    deltaLabel: '−0,50 %',
    note: 'Meilleur résultat grâce au masque de correction',
  },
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
    id: 'inn',
    name: 'INN (Lossless · ZIP)',
    imagesTested: '19 551',
    originalSize: '1 281 294 336 o',
    compressedSize: '672 596 395 o',
    reductionPct: '47,51 %',
    ratio: '1,905:1',
    maxDiff: '0',
    modelIncluded: 'Non',
  },
  {
    id: 'zeromask',
    name: 'ZeroMaskCNN',
    imagesTested: '6 248',
    originalSize: '390,50 MB',
    compressedSize: '203,204 MB',
    reductionPct: '47,96 %',
    ratio: '1,922:1',
    maxDiff: '0',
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
    method: 'INN + ZeroMask (Lossless)',
    category: 'Modèle proposé',
    reductionPct: '',
    ratio: '',
    psnrFull: '',
    psnrBrain: '',
    ssimFull: '',
    ssimBrain: '',
    maxDiff: '',
  },
  {
    id: 'zip-eval',
    method: 'ZIP / DEFLATE (niv. 6)',
    category: 'Sans perte classique',
    reductionPct: '',
    ratio: '',
    psnrFull: '',
    psnrBrain: '',
    ssimFull: '',
    ssimBrain: '',
    maxDiff: '',
  },
  {
    id: 'jp2-eval',
    method: 'JPEG2000 Lossless',
    category: 'Sans perte float32',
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
  { id: 'ec1', label: 'Utiliser le même jeu de test (slices_splits.csv) pour chaque méthode.' },
  { id: 'ec2', label: 'Vérifier l’identité bit-à-bit (différence max = 0) pour les méthodes sans perte.' },
  { id: 'ec3', label: 'Calculer PSNR et SSIM sur l’image entière ET sur le masque cerveau (img > 0.05).' },
  { id: 'ec4', label: 'Préciser si les poids du modèle (.pth) sont inclus dans la taille finale.' },
  { id: 'ec5', label: 'Comparer le modèle avec ZIP / DEFLATE et JPEG2000 Lossless dans des conditions identiques.' },
];


