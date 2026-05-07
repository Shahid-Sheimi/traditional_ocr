# Preprocessing Notes

## Implemented Steps

### 1. Deskewing (Hough Line Transform)
**Why it helps for handwriting:** Handwritten text often has natural slant and scanning can introduce additional rotation. Hough lines detect text baseline orientation.
**What artifact it removes:** Rotated/skewed lines that confuse OCR character segmentation.

### 2. Contrast Enhancement (CLAHE)
**Why it helps for handwriting:** Pencil/pen pressure varies, creating faint and dark strokes in same document.
**What artifact it removes:** Low-contrast text that blends into paper background.

### 3. Noise Removal (Median Filtering)
**Why it helps for handwriting:** Scanners introduce sensor noise; paper texture creates background interference.
**What artifact it removes:** Speckles mistaken as ink dots or broken character strokes.

### 4. Adaptive Binarisation (Gaussian)
**Why it helps for handwriting:** Lighting varies across scanned pages; shadowed areas lose detail.
**What artifact it removes:** Gray pixels that confuse OCR thresholding algorithms.

### 5. Morphological Opening
**Why it helps for handwriting:** Small ink blobs or paper fibers create noise after thresholding.
**What artifact it removes:** Isolated pixels while preserving character connectivity.

## Considered but Not Included

### Stroke Normalisation
I considered but decided not to include stroke width normalization. While it could theoretically help with handwriting variation, it requires complex skeletonization and thinning operations that risk breaking character connectivity in handwritten text where strokes often overlap or have inconsistent thickness. Traditional OCR engines (Tesseract, EasyOCR) already have built-in stroke width handling that performs adequately without this preprocessing step.