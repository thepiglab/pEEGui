// The model registry for predictions: encoders (Hugging Face model repos, pinned commits, file sizes, SHA-256),
// where their heads are, and what each head reads and answers. Facts only: no scores of any kind. Generated from
// the published head files; a head's `scores` block is dropped when it is parsed (predict.js parseHead).

/** The public Space that publishes the WebAssembly runtime and the heads of three encoders, at a pinned commit. */
export const SPACE = { repo: 'mkieffer/eeg-encoder-demo', commit: '5f2efd19e8a1a0b65cf2bcb50da64a2e8185eb5d' };

/** The runtime's builds, served by the local server at /runtime/<build>/ (eegview/runtime.py). */
export const RUNTIME = { base: './runtime/', builds: ['mt-relaxed', 'mt', 'relaxed', 'simd', 'base'] };

/** The encoders' licence, in short; the full text and model card are on each repo's page. */
export const LICENCE = {
  id: 'eegfm-responsible-use',
  summary: 'These encoders are released under the eegfm responsible-use licence. In short: do not use them to identify '
    + 'people or to watch them, do not make them the only basis of a clinical decision, and keep these terms with any copy.',
};

export const ENCODERS = [
  {
    id: 'xl-clin',
    name: 'XL clinical',
    repo: 'mkieffer/eegfm-encoder-v29-xl-salt-clin',
    commit: '03803ade2a9542dc1cbe5ab64f024c86c879144e',
    d: 1280,
    sub: 'Largest · 13 heads · about 1 to 3 s a window',
    lead: 'Largest and most thorough · about 1 to 3 s a window',
    speed: [1, 3],
    files: {
      int8: {
        file: 'w12b_v29_xl_sc_20k_s1_i8.npz',
        bytes: 292429500,
        sha256: '6da36c6944d63d2b3292e995ca335332bba85a3b47e9eeab56c26624179b712a',
        dot7: true
      },
      f16: {
        file: 'w12b_v29_xl_sc_20k_s1_f16.npz',
        bytes: 566905212,
        sha256: '1e49f82a1c8baf0b64a20187336dfed5c45e51f62c0f9424951f85d4f245e495',
        dot7: false
      }
    },
    heads: {
      space: 'assets/m/v29-xl-salt-clin/heads/',
      files: {
        hms_seizure: [43066, 'b7c0cb0aed70904ea7d662446ba1f26e2022f0eb64e30f89594d0b0a941f11e7'],
        siena: [42868, 'da01b12f2bca85eac319bfa343d4548c0f9273ddcd4bacd66113ecf5ed7a6053'],
        chbmit: [43096, '63b79af8b6fb65e20a2f1560331bbbac5ef9b7068420d1ba44b68aa904658477'],
        hms6: [117116, '7ff25215bfa95f815a43b80620c2856aa2169a3ae7a01cb791f216dc51321f9e'],
        nmt_abnormal: [43278, 'd07a8f44e299d5fa417455c677d5c2c0a940337b6d7e9c9358cf913400b39597'],
        hmc: [103015, 'd30ae44342a08fde7ae037365b32075db93f1b3264906f311fcf2e5b33332518'],
        nmt_event: [40943, '6e5bb4482ffb1374106eb2b99ef2a8ae99c1ba7373d7bbf8416d70c2ecb71912'],
        nmt_event_type: [104037, '4b5d8b72d4b0d0a39a3fb8d7c5daa35f8f76aa9f108b5ebc38a935852e015de1'],
        nmt_event_side: [42934, '0355086a88a958640f813a2d042ea1633d9c1459fea5a107bb4175997369267a'],
        hms_lat_pd: [42776, '30b1f9a13bdb5bc6ad3cd3f2200150e172fa25791329223c235a2a94cd6fd335'],
        hms_lat_rda: [42789, '620fb41890e03f7e9762bc64602914d2c093adca6a721965a1d0bf62e3f67bf3'],
        adftd: [73332, 'fb1bdc00972c11efe34e3a258bd09427d585f87c41eaff60edf866b7b3451149'],
        physionet_mi: [86249, 'c651fc2522028c3e31487bb180b7369f3c7acbf785a32c7ace9c17c7522f1cbd']
      }
    },
    tasks: ['hms_seizure', 'siena', 'chbmit', 'hms6', 'nmt_abnormal', 'hmc', 'nmt_event', 'nmt_event_type', 'nmt_event_side', 'hms_lat_pd', 'hms_lat_rda', 'adftd', 'physionet_mi']
  },
  {
    id: 'xl',
    name: 'XL',
    repo: 'mkieffer/eegfm-encoder-v29-xl-salt',
    commit: 'e16019558c61b13cdfc5588c28816a2b439e9a1a',
    d: 1280,
    sub: 'Largest · 13 heads · about 1 to 3 s a window',
    lead: 'Largest, trained on many collections · about 1 to 3 s a window',
    speed: [1, 3],
    files: {
      int8: {
        file: 'w12a_v29_xl_salt_d24_25k_s1_i8.npz',
        bytes: 292429524,
        sha256: '462168891cf8e37f3bccc090c4f10f966b2a4db19621c61b8c01659121365787',
        dot7: true
      },
      f16: {
        file: 'w12a_v29_xl_salt_d24_25k_s1_f16.npz',
        bytes: 566905236,
        sha256: '08fe852838f2ba5fe1d1166d88e93c07000a2ee593504345015f6a071b57330f',
        dot7: false
      }
    },
    heads: {
      space: 'assets/m/v29-xl-salt/heads/',
      files: {
        hms_seizure: [42588, 'd3d0dd903f8fce0d9cf32734148a02d4ae831351ca2bb6318b2d63ef35b3b524'],
        siena: [42931, '634b8d696172dc44ee994c6cf9bd6fbf16ebd92c856f9bc5e755fd820706faeb'],
        chbmit: [43094, 'babdb076c50b9fd73fbda4d95dfad7240ac21dd5c3cc757a6a31d1ecd0997b65'],
        hms6: [120196, 'b36ce50662feedd399afd6db2fec46145d5dcfd0b5cd4abb8e797293a65fb53a'],
        nmt_abnormal: [41884, '21ebc177e3d680c83004cbef9c8cbca1b1881df864af390c331043984269350d'],
        hmc: [102918, '8101e2d8fb8b342c93e1f73fe6d089ef1244a993f801479d96df677b87b53b99'],
        nmt_event: [41920, 'f155505ec9d82da5adc65d31e9f1a93ea7ccac315d151c3fffa258a327d55727'],
        nmt_event_type: [106469, 'c45dc38329362c869580100f87afc9971edf2dd9767344c4bdf5b7aa3bb6dba8'],
        nmt_event_side: [43166, '2dec3b541b6a5d0c2b57de7634ddb8de9470457efdd783f2fad82ab5a7dd3fb1'],
        hms_lat_pd: [43278, '5062584d17c4105d35be0f4685a903210df59ee059a2240d9c31eb936becda47'],
        hms_lat_rda: [42115, 'f8b7cb1d1e98763dbe79a09c2082bacdda9d4c40add2faa759c267633fa75540'],
        adftd: [73499, 'f33e81f1a8f3c706ac92a89f8e85d305733e18fc3a7f3ba735b13decec744045'],
        physionet_mi: [84497, '45062b3c23a9d6b0d4b22178e5c77b8ee2c759de617a7a7313d1667f937bcdb2']
      }
    },
    tasks: ['hms_seizure', 'siena', 'chbmit', 'hms6', 'nmt_abnormal', 'hmc', 'nmt_event', 'nmt_event_type', 'nmt_event_side', 'hms_lat_pd', 'hms_lat_rda', 'adftd', 'physionet_mi']
  },
  {
    id: '110m',
    name: '110M',
    repo: 'mkieffer/eegfm-encoder-v29-salt-110m',
    commit: '9f939f346ada273999d5255c9f69c573e2ba766d',
    d: 768,
    sub: 'Three times faster · 13 heads · best for whole recordings',
    lead: 'Three times faster · about 0.3 to 1 s a window',
    speed: [0.3, 1],
    files: {
      int8: {
        file: 'v29_salt_l110_d23_20k_s1_i8.npz',
        bytes: 92109684,
        sha256: '58e64be3bdb77906d64ae76717a1bda1c2a01f834e80b335175739df09599cbf',
        dot7: true
      },
      f16: {
        file: 'v29_salt_l110_d23_20k_s1_f16.npz',
        bytes: 176648928,
        sha256: '220a00ea614e3994ca49721c564edddf8fd765659f370587c8d77b1569ae256a',
        dot7: false
      }
    },
    heads: {
      space: 'assets/m/v29-salt-110m/heads/',
      files: {
        hms_seizure: [26190, 'b7c64354d7ecba82380594bb8928630e0d4345b2434d6925982ec2ab6306b9b3'],
        siena: [26424, 'b0aaab33da441d3d09a950bd226e80ad6e9dc3fa6daec1323c8bc204feee5207'],
        chbmit: [25544, '400ad172abcfcae767472944986f6890f08d9df4476ca93227d0e3625adf1e1b'],
        hms6: [70832, 'a2a4f9e8eb5fdaf250869ade993f7ce8c5452f5a83bc117f53ecc75e59aa5fc5'],
        nmt_abnormal: [26617, 'dff7409ed7f08a0d4fa946e3edd0e6aac2d723f02bfbcb850c6f8dd72a83ada4'],
        hmc: [60731, 'f385711c203c09364eb54ec6f62a64f4f6ea4f9a380c0d0f30ee36e6cfb79f88'],
        nmt_event: [25089, '9d4cc990e3d3818ed6b19119640bc112e8fb5ab2697206a50ac8f247ca7e93df'],
        nmt_event_type: [64028, 'f1f6d31bf483945c88db14f4a392f11677ec242d9a0eb0eca50fd6605cc9ab69'],
        nmt_event_side: [26554, '21d5eb7249c4b8edac5da7eb506936961f9e387d573d88db20251a9b786794ac'],
        hms_lat_pd: [26335, '64ca58f5caf1a3f938621b69a720e8328c25a6331f51753346796e536171bf29'],
        hms_lat_rda: [25936, '9d07490d1355222bef16f35daf42787df2bdf1a2231d485ed7392f9f41239415'],
        adftd: [44670, '0f1a98f7184ab6bf140344f626f25ab7f7841b2c823fa051739d40d624f0b0f4'],
        physionet_mi: [53431, 'aad8b748c02e5fae4ab6a39d58fa589c372d7963764f3967cf0d63bddc057698']
      }
    },
    tasks: ['hms_seizure', 'siena', 'chbmit', 'hms6', 'nmt_abnormal', 'hmc', 'nmt_event', 'nmt_event_type', 'nmt_event_side', 'hms_lat_pd', 'hms_lat_rda', 'adftd', 'physionet_mi']
  },
  {
    id: 'xl-clin-40k',
    name: 'XL clinical 40k',
    repo: 'mkieffer/eegfm-encoder-v29-xl-salt-clin-40k',
    commit: '5ec56017c009d2c2b20cf5122e2623702e37301d',
    d: 1280,
    sub: 'Longer training · 9 heads, no ICU patterns',
    lead: 'Longer training · 9 heads, no ICU patterns',
    speed: [1, 3],
    files: {
      int8: {
        file: 'w13c_v29_xl_sc_40k_s0_i8.npz',
        bytes: 292429500,
        sha256: 'f2a157b7a358a9ca369a7c2be73b27e94631903c9ce6aafb76c473b4987e66dc',
        dot7: false
      },
      f16: {
        file: 'w13c_v29_xl_sc_40k_s0_f16.npz',
        bytes: 566905212,
        sha256: 'd37f2e3c54128f705871c9c2a8679610efacff3e22ef784f7c1c25106cf43058',
        dot7: false
      }
    },
    heads: {
      repo: 'heads/',
      files: {
        siena: [42811, 'e160d11831475fa004e749e3998e450b5d82b917fdacdd49754f4c64709edab1'],
        chbmit: [42968, '840a0bedac7a2a338896a1348a2c3ae8cdf513df2e1fe44d259cab6428580dc9'],
        nmt_abnormal: [43205, '57ef5f61a50fa38592346974804b91b2a85058fee5680632aca8d5852b8f4aab'],
        hmc: [102942, '16f0b0bb98b016e81c2d991ea7675ffcd7fda5008b286af664b96067d2ab06e9'],
        nmt_event: [42587, '766ab886a8bd1bce5f196f5eec4f2b79248f1372b8b30f7a1fc295e11b8d9ad7'],
        nmt_event_type: [99640, '3ed552aad73f3b7ca5edeebf15b2409ce90e31c2a997ce45ec746579cf77c77a'],
        nmt_event_side: [42433, '525aa19bb9a610122044e5119d09205296f0468eca8d72c0d63a2d82f73c4446'],
        adftd: [73377, 'cba7e13c85c3797e339f0d632461e2af048c94e92136be33f1456d77650a8fbc'],
        physionet_mi: [86158, 'd49f43a448d3dbb44c2d29a7037cfb14546a59817a942afa2faf31917cfd0cc4']
      }
    },
    tasks: ['siena', 'chbmit', 'nmt_abnormal', 'hmc', 'nmt_event', 'nmt_event_type', 'nmt_event_side', 'adftd', 'physionet_mi']
  }
];

export const HEADS = [
  {
    id: 'hms_seizure',
    name: 'Seizure (ICU)',
    kind: 'binary',
    level: 'window',
    classes: ['not_seizure', 'seizure'],
    labels: ['not seizure', 'seizure'],
    tokens: ['--a5', '--a1'],
    noneClass: 0,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'],
    ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    needs: 'needs 19 electrodes',
    trainedOn: 'the HMS intensive-care EEG, with expert votes',
    expert: 'seizure'
  },
  {
    id: 'siena',
    name: 'Seizure (Siena)',
    kind: 'binary',
    level: 'window',
    classes: ['background', 'seizure'],
    labels: ['background', 'seizure'],
    tokens: ['--a5', '--a1'],
    noneClass: 0,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'],
    ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    needs: 'needs 19 electrodes',
    trainedOn: 'the Siena seizure recordings',
    expert: 'seizure'
  },
  {
    id: 'chbmit',
    name: 'Seizure (CHB-MIT)',
    kind: 'binary',
    level: 'window',
    classes: ['background', 'seizure'],
    labels: ['background', 'seizure'],
    tokens: ['--a5', '--a1'],
    noneClass: 0,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1-F7', 'F7-T3', 'T3-T5', 'T5-O1', 'FP2-F8', 'F8-T4', 'T4-T6', 'T6-O2', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2'],
    ids: [73, 74, 75, 76, 77, 78, 79, 80, 87, 88, 89, 90, 91, 92, 93, 94],
    needs: 'needs 16 bipolar pairs',
    trainedOn: 'the CHB-MIT seizure recordings',
    expert: 'seizure'
  },
  {
    id: 'hms6',
    name: 'ICU patterns',
    kind: 'stacked',
    level: 'window',
    classes: ['seizure', 'lpd', 'gpd', 'lrda', 'grda', 'other'],
    labels: ['seizure', 'LPD', 'GPD', 'LRDA', 'GRDA', 'other'],
    tokens: ['--a1', '--a2', '--a3', '--a4', '--a7', '--a5'],
    noneClass: 5,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'],
    ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    needs: 'needs 19 electrodes',
    trainedOn: 'the HMS intensive-care EEG, with expert votes',
    expert: 'votes'
  },
  {
    id: 'nmt_abnormal',
    name: 'Abnormal',
    kind: 'binary',
    level: 'recording',
    classes: ['normal', 'abnormal'],
    labels: ['normal', 'abnormal'],
    tokens: ['--a5', '--c-muted'],
    noneClass: 0,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'],
    ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    needs: 'needs 19 electrodes',
    trainedOn: 'the NMT clinical recordings',
    expert: null
  },
  {
    id: 'hmc',
    name: 'Sleep stage',
    kind: 'stages',
    level: 'window',
    classes: ['W', 'N1', 'N2', 'N3', 'R'],
    labels: ['W', 'N1', 'N2', 'N3', 'R'],
    tokens: ['--s-w', '--s-n1', '--s-n2', '--s-n3', '--s-r'],
    noneClass: -1,
    window_s: 30.0,
    T: 6000,
    channels: ['F4', 'C4', 'O2', 'C3'],
    ids: [6, 11, 19, 9],
    needs: 'needs F4, C4, O2, C3',
    trainedOn: 'the HMC sleep recordings',
    expert: 'stages'
  },
  {
    id: 'nmt_event',
    name: 'Event or none',
    kind: 'binary',
    level: 'window',
    classes: ['no_event', 'event'],
    labels: ['no event', 'event'],
    tokens: ['--a5', '--a6'],
    noneClass: 0,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'],
    ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    needs: 'needs 19 electrodes',
    trainedOn: 'the NMT-Events expert marks',
    expert: 'nmt_event'
  },
  {
    id: 'nmt_event_type',
    name: 'Event type',
    kind: 'stacked',
    level: 'window',
    classes: ['delta_waves', 'polyspike', 'sharp_wave', 'slow_wave', 'spike_wave'],
    labels: ['delta waves', 'polyspike', 'sharp wave', 'slow wave', 'spike and wave'],
    tokens: ['--a1', '--a2', '--a3', '--a4', '--a7'],
    noneClass: -1,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'],
    ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    needs: 'needs 19 electrodes',
    trainedOn: 'the NMT-Events expert marks',
    expert: 'nmt_type'
  },
  {
    id: 'nmt_event_side',
    name: 'Event side',
    kind: 'pair',
    level: 'window',
    classes: ['left', 'right'],
    labels: ['left', 'right'],
    tokens: ['--c-left', '--c-right'],
    noneClass: -1,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'],
    ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    needs: 'needs 19 electrodes',
    trainedOn: 'the NMT-Events expert marks',
    expert: 'nmt_side',
    parent: 'nmt_event'
  },
  {
    id: 'hms_lat_pd',
    name: 'GPD or LPD',
    kind: 'pair',
    level: 'window',
    classes: ['gpd', 'lpd'],
    labels: ['GPD', 'LPD'],
    tokens: ['--a3', '--a2'],
    noneClass: -1,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'],
    ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    needs: 'needs 19 electrodes',
    trainedOn: 'the HMS intensive-care EEG, with expert votes',
    expert: null,
    parent: 'hms6'
  },
  {
    id: 'hms_lat_rda',
    name: 'GRDA or LRDA',
    kind: 'pair',
    level: 'window',
    classes: ['grda', 'lrda'],
    labels: ['GRDA', 'LRDA'],
    tokens: ['--a7', '--a4'],
    noneClass: -1,
    window_s: 10.0,
    T: 2000,
    channels: ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'],
    ids: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    needs: 'needs 19 electrodes',
    trainedOn: 'the HMS intensive-care EEG, with expert votes',
    expert: null,
    parent: 'hms6'
  },
  {
    id: 'adftd',
    name: 'Dementia',
    kind: 'stacked',
    level: 'recording',
    classes: ['control', 'alzheimers', 'frontotemporal'],
    labels: ['control', 'Alzheimer’s', 'frontotemporal'],
    tokens: ['--a5', '--a1', '--a2'],
    noneClass: 0,
    window_s: 5.0,
    T: 1000,
    channels: ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'CZ', 'PZ'],
    ids: [1, 2, 4, 6, 9, 11, 14, 16, 18, 19, 3, 7, 8, 12, 13, 17, 5, 10, 15],
    needs: 'needs 19 electrodes',
    trainedOn: 'the ADFTD resting-state recordings',
    expert: null
  },
  {
    id: 'physionet_mi',
    name: 'Motor imagery',
    kind: 'stacked',
    level: 'window',
    classes: ['left_fist', 'right_fist', 'both_fists', 'both_feet'],
    labels: ['left fist', 'right fist', 'both fists', 'both feet'],
    tokens: ['--a1', '--a2', '--a3', '--a4'],
    noneClass: -1,
    window_s: 4.0,
    T: 800,
    channels: ['FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'FP1', 'FPZ', 'FP2', 'AF7', 'AF3', 'AFZ', 'AF4', 'AF8', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'FT7', 'FT8', 'T3', 'T4', '<unk>', '<unk>', 'TP7', 'TP8', 'T5', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'T6', 'PO7', 'PO3', 'POZ', 'PO4', 'PO8', 'O1', 'OZ', 'O2', 'IZ'],
    ids: [39, 37, 35, 41, 36, 38, 40, 46, 9, 44, 10, 45, 11, 47, 52, 50, 48, 54, 49, 51, 53, 1, 24, 2, 28, 26, 30, 27, 29, 3, 33, 4, 31, 5, 32, 6, 34, 7, 42, 43, 8, 12, 0, 0, 55, 56, 13, 59, 14, 57, 15, 58, 16, 60, 17, 63, 61, 65, 62, 64, 18, 25, 19, 66],
    needs: 'needs 64 electrodes',
    trainedOn: 'the PhysioNet motor imagery recordings',
    expert: null
  }
];
