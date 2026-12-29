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
  { id: 'ep1', epoch: 'Époque 1', trainLoss: '', valLoss: '' },
  { id: 'ep2', epoch: 'Époque 2', trainLoss: '', valLoss: '' },
  { id: 'ep3', epoch: 'Époque 3', trainLoss: '', valLoss: '' },
];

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
    name: 'INN (Lossless)',
    imagesTested: '',
    originalSize: '',
    compressedSize: '',
    reductionPct: '',
    ratio: '',
    maxDiff: '',
    modelIncluded: 'Non',
  },
  {
    id: 'zeromask',
    name: 'ZeroMaskCNN',
    imagesTested: '',
    originalSize: '',
    compressedSize: '',
    reductionPct: '',
    ratio: '',
    maxDiff: '',
    modelIncluded: 'Oui',
  },
  {
    id: 'uint32',
    name: 'Test global UINT32',
    imagesTested: '',
    originalSize: '',
    compressedSize: '',
    reductionPct: '',
    ratio: '',
    maxDiff: '',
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
  { id: 'inn-eval', method: 'INN (Lossless)', category: 'Modèle proposé', reductionPct: '', ratio: '', psnrFull: '', psnrBrain: '', ssimFull: '', ssimBrain: '', maxDiff: '' },
  { id: 'zeromask-eval', method: 'ZeroMaskCNN', category: 'Modèle proposé', reductionPct: '', ratio: '', psnrFull: '', psnrBrain: '', ssimFull: '', ssimBrain: '', maxDiff: '' },
  { id: 'zip-eval', method: 'ZIP / DEFLATE (niv. 6)', category: 'Sans perte classique', reductionPct: '', ratio: '', psnrFull: '', psnrBrain: '', ssimFull: '', ssimBrain: '', maxDiff: '' },
  { id: 'jp2-eval', method: 'JPEG2000 Lossless', category: 'Sans perte float32', reductionPct: '', ratio: '', psnrFull: '', psnrBrain: '', ssimFull: '', ssimBrain: '', maxDiff: '' },
  { id: 'jpeg-eval', method: 'JPEG (q=85)', category: 'Avec perte classique', reductionPct: '', ratio: '', psnrFull: '', psnrBrain: '', ssimFull: '', ssimBrain: '', maxDiff: '' },
];

export const EVAL_CHECKLIST = [
  { id: 'ec1', label: 'Utiliser le même jeu de test (slices_splits.csv) pour chaque méthode.' },
  { id: 'ec2', label: 'Vérifier l’identité bit-à-bit (différence max = 0) pour les méthodes sans perte.' },
  { id: 'ec3', label: 'Calculer PSNR et SSIM sur l’image entière ET sur le masque cerveau (img > 0.05).' },
  { id: 'ec4', label: 'Préciser si les poids du modèle (.pth) sont inclus dans la taille finale.' },
  { id: 'ec5', label: 'Comparer le modèle avec ZIP, JPEG et JPEG2000 dans des conditions identiques.' },
];
