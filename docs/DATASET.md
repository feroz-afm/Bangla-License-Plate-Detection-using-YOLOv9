# Dataset: Bangla LPDB-A

**Bangla LPDB-A** (Shomee & Sams, DICTA 2021) is described by its authors as the first complete publicly
available dataset of Bangladeshi vehicle images with visible Bangla license plates. It covers almost all
vehicle types in Bangladesh, excluding army, police and government vehicles.

- Source: [Zenodo record 4718238](https://zenodo.org/records/4718238) (also mirrored on Kaggle as `bangla-lpdb-a`)
- Paper: [IEEE Xplore 9647284](https://ieeexplore.ieee.org/document/9647284), DOI `10.1109/DICTA52665.2021.9647284`

## The two parts
| Part | Folder | Content | Original classes | Images used here |
|---|---|---|---|---|
| 1 | `Bangladeshi_Vehicle_Image_with_visible_license_plate` | Full vehicle images, one box per plate | 1 | 1,929 |
| 2 | `Bangla_License_Plate` | Cropped plates (synthetic + cropped from part 1), boxes on words, letters and digits | 102 | 2,663 |
| | | **Total** | | **4,592 images, 24,174 boxes** |

## Bangladeshi plate layout (BRTA standard)
![BRTA plate layout](../assets/brta_license_plate_layout.png)

A standard plate has two lines: **city name + "Metro" + vehicle class letter** on top, and
**class number + vehicle number** in Bangla digits below.

## Pre-processing in this project
1. **Merge** both parts into one folder, prefixing file names with the part name to avoid collisions.
2. **Split** randomly 70 / 20 / 10:

   | Split | Images | Boxes |
   |---|---:|---:|
   | Train | 3,214 | 17,069 |
   | Validation | 918 | 4,841 |
   | Test | 460 | 2,264 |

3. **Relabel** every box to class `0` (`license_plate`) and keep only valid normalised boxes
   (24,174 kept, 0 dropped). Ultralytics also removed 9 duplicate labels.

![Dataset split](../assets/graphs/dataset_split.png)

## Important note on labels
Because part 2 is annotated at **word / letter / digit level**, relabelling everything to one class means
most boxes (about 5.3 per image on average) mark *text regions inside a plate*, not whole plates. The
label distribution graph shows this: most boxes are small and arranged in the two text rows of a plate.

![Labels distribution](../assets/graphs/labels_distribution.jpg)

For pure plate localisation on vehicle images, train on part 1 only:
`python src/prepare_dataset.py --src "<LPDB-A path>" --out data/LPDB_plates --plates-only`.
Part 2 with its original 102 classes is better suited to a second-stage character recognition model.
