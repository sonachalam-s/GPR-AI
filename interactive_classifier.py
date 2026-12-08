"""
Interactive Visual Classifier for GPR Images
=============================================
View each GPR B-scan image and classify it interactively.

Usage:
    python interactive_classifier.py --staging ./staging
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List

try:
    import tkinter as tk
    from tkinter import messagebox
    from tkinter.scrolledtext import ScrolledText
    from PIL import Image, ImageTk
    HAS_GUI = True
except ImportError:
    HAS_GUI = False

MAIN_CLASSES = ["metal_rods", "metal_pipes", "pvc_pipe", "chemicals", "miscellaneous"]
SUB_CLASSES = ["live_wire", "non_live_wire", "void", "water_body", "roots"]

# Class descriptions for GUI
CLASS_INFO = {
    "metal_rods": "Sharp, point-like hyperbola. Very high amplitude, small spread.",
    "metal_pipes": "Wider hyperbola than rods. High amplitude. Larger diameter.",
    "pvc_pipe": "Hyperbolic but lower amplitude than metal. Diffuse boundaries.",
    "chemicals": "Weak signature. Low amplitude. No clear hyperbola.",
    "live_wire": "Sharp linear reflection (wire). Very bright, continuous.",
    "non_live_wire": "Weaker linear reflection. Lower amplitude than live wire.",
    "void": "Polarity inversion. Flat boundary. Dark/light flip.",
    "water_body": "Horizontal layer. Polarity inversion. Signal attenuation below.",
    "roots": "Thin, branching patterns. Low amplitude. Vertical orientation.",
}

CLASS_GUIDE_TEXT = """
GPR B-SCAN CLASS IDENTIFICATION GUIDE

1) METAL_RODS
- Sharp, point-like hyperbola, very high amplitude.

2) METAL_PIPES
- Wider hyperbola than rods, still high amplitude.

3) PVC_PIPE
- Hyperbolic but weaker and more diffuse than metal.

4) CHEMICALS
- Weak or irregular reflection, no clear hyperbola.

5) MISCELLANEOUS SUBTYPES
- live_wire: bright, strong linear reflection.
- non_live_wire: weaker linear reflection.
- void: polarity inversion, often flat boundary.
- water_body: horizontal layer, attenuation below.
- roots: thin branching low-amplitude reflections.

Quick tree:
Hyperbola?
- Yes -> sharp small peak: metal_rods
- Yes -> wider bright arc: metal_pipes
- Yes -> weak diffuse arc: pvc_pipe
- No -> check inversion/layers/lines/branches -> miscellaneous
- Otherwise -> chemicals
"""


def _file_sha1(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _make_unique_name(img_path: Path) -> str:
    src_key = str(img_path.resolve()).replace("\\", "/")
    key_hash = hashlib.sha1(src_key.encode("utf-8", errors="ignore")).hexdigest()[:10]
    data_hash = _file_sha1(img_path)[:10]
    return f"{img_path.stem}__{key_hash}_{data_hash}{img_path.suffix.lower()}"


def import_sources_to_staging(source_dirs: List[Path], staging_dir: Path) -> int:
    staging_dir.mkdir(parents=True, exist_ok=True)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    imported = 0

    for source_dir in source_dirs:
        if not source_dir.exists():
            continue

        images = [
            p for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in image_exts
        ]

        for img_path in images:
            dest = staging_dir / _make_unique_name(img_path)
            if dest.exists():
                continue
            shutil.copy2(img_path, dest)
            imported += 1

    return imported


def apply_classifications_to_dataset(staging_dir: Path, dataset_dir: Path, classified: Dict[str, str]) -> tuple[int, int]:
    moved = 0
    skipped = 0

    for filename, class_path in classified.items():
        src = staging_dir / filename
        if not src.exists():
            skipped += 1
            continue

        dest_dir = dataset_dir / class_path
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / filename

        if dest.exists():
            base, ext = filename.rsplit(".", 1) if "." in filename else (filename, "")
            counter = 1
            while dest.exists():
                new_name = f"{base}_{counter}.{ext}" if ext else f"{base}_{counter}"
                dest = dest_dir / new_name
                counter += 1

        shutil.move(str(src), str(dest))
        moved += 1

    return moved, skipped


class GUIClassifier:
    def __init__(self, staging_dir: Path, dataset_dir: Path):
        self.staging_dir = staging_dir
        self.dataset_dir = dataset_dir
        self.image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

        self.images: list[Path] = sorted([
            f for f in staging_dir.iterdir()
            if f.is_file() and f.suffix.lower() in self.image_exts
        ])

        self.current_idx = 0
        self.classified: Dict[str, str] = {}
        self.load_progress()

        self.window = tk.Tk()
        self.window.title("GPR Image Classifier")
        self.window.geometry("1000x800")

        self.setup_ui()
        self.bind_shortcuts()

    def load_progress(self) -> None:
        progress_file = self.staging_dir / ".progress.json"
        if progress_file.exists():
            try:
                self.classified = json.loads(progress_file.read_text())
                self.current_idx = len(self.classified)
            except:
                pass

    def save_progress(self) -> None:
        progress_file = self.staging_dir / ".progress.json"
        progress_file.write_text(json.dumps(self.classified, indent=2))

    def setup_ui(self) -> None:
        # Top info bar
        info_frame = tk.Frame(self.window, bg="#1e1e1e")
        info_frame.pack(fill=tk.X, padx=10, pady=5)

        self.progress_label = tk.Label(
            info_frame,
            text=f"Progress: {self.current_idx}/{len(self.images)}",
            font=("Arial", 12, "bold"),
            fg="white",
            bg="#1e1e1e",
        )
        self.progress_label.pack(side=tk.LEFT)

        tk.Button(
            info_frame,
            text="Guide ?",
            command=self.open_guide_window,
            font=("Arial", 10, "bold"),
            bg="#2b7a2b",
            fg="white",
        ).pack(side=tk.RIGHT, padx=5)

        # Image display area
        self.image_frame = tk.Frame(self.window, bg="black")
        self.image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.image_label = tk.Label(self.image_frame, bg="black")
        self.image_label.pack(fill=tk.BOTH, expand=True)

        # Filename label
        self.filename_label = tk.Label(
            self.window, text="", font=("Arial", 10), fg="gray"
        )
        self.filename_label.pack(pady=5)

        # Class info
        self.info_label = tk.Label(
            self.window, text="", font=("Arial", 9), fg="yellow", wraplength=800, justify=tk.LEFT
        )
        self.info_label.pack(pady=5)

        self.class_count_label = tk.Label(
            self.window, text="", font=("Arial", 9), fg="#4ec9b0"
        )
        self.class_count_label.pack(pady=2)

        self.shortcut_label = tk.Label(
            self.window,
            text="Shortcuts: 1-5 class/subclass | B back | S skip | A apply | G guide | Q save+quit",
            font=("Arial", 9),
            fg="#dcdcaa",
        )
        self.shortcut_label.pack(pady=2)

        # Button grid for main classes
        button_frame = tk.Frame(self.window)
        button_frame.pack(fill=tk.X, padx=10, pady=10)

        self.main_buttons = {}
        for i, cls in enumerate(MAIN_CLASSES):
            btn = tk.Button(
                button_frame,
                text=cls.replace("_", "\n"),
                command=lambda c=cls: self.select_class(c),
                width=12,
                height=3,
                font=("Arial", 9),
                bg="#0e639c",
                fg="white",
            )
            btn.grid(row=0, column=i, padx=5, sticky="ew")
            self.main_buttons[cls] = btn

        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)
        button_frame.columnconfigure(2, weight=1)
        button_frame.columnconfigure(3, weight=1)
        button_frame.columnconfigure(4, weight=1)

        # Sub-class frame (initially hidden)
        self.subclass_frame = tk.Frame(self.window)

        self.subclass_buttons = {}
        for i, sub in enumerate(SUB_CLASSES):
            btn = tk.Button(
                self.subclass_frame,
                text=sub.replace("_", "\n"),
                command=lambda s=sub: self.select_subclass(s),
                width=12,
                height=2,
                font=("Arial", 9),
                bg="#ce9178",
                fg="black",
            )
            btn.grid(row=0, column=i, padx=5, sticky="ew")
            self.subclass_buttons[sub] = btn

        for i in range(len(SUB_CLASSES)):
            self.subclass_frame.columnconfigure(i, weight=1)

        # Control buttons
        control_frame = tk.Frame(self.window)
        control_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Button(
            control_frame,
            text="⬅ Back",
            command=self.prev_image,
            font=("Arial", 10),
            bg="#636363",
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            control_frame,
            text="Skip",
            command=self.skip_image,
            font=("Arial", 10),
            bg="#636363",
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            control_frame,
            text="Save & Quit ✓",
            command=self.save_and_quit,
            font=("Arial", 10, "bold"),
            bg="#00aa00",
        ).pack(side=tk.RIGHT, padx=5)

        tk.Button(
            control_frame,
            text="Apply to Dataset",
            command=self.apply_to_dataset,
            font=("Arial", 10, "bold"),
            bg="#007acc",
            fg="white",
        ).pack(side=tk.RIGHT, padx=5)

        self.show_image()

    def bind_shortcuts(self) -> None:
        self.window.bind("<Key>", self.handle_keypress)

    def handle_keypress(self, event) -> None:
        key = event.char.lower() if event.char else ""

        main_keymap = {
            "1": "metal_rods",
            "2": "metal_pipes",
            "3": "pvc_pipe",
            "4": "chemicals",
            "5": "miscellaneous",
        }
        sub_keymap = {
            "1": "live_wire",
            "2": "non_live_wire",
            "3": "void",
            "4": "water_body",
            "5": "roots",
        }

        if key in {"b"}:
            self.prev_image()
            return
        if key in {"s"}:
            self.skip_image()
            return
        if key in {"a"}:
            self.apply_to_dataset()
            return
        if key in {"g"}:
            self.open_guide_window()
            return
        if key in {"q"}:
            self.save_and_quit()
            return

        # If sub-class panel is visible, number keys map to sub-classes.
        if self.subclass_frame.winfo_ismapped() and key in sub_keymap:
            self.select_subclass(sub_keymap[key])
            return

        # Otherwise number keys map to main classes.
        if key in main_keymap:
            self.select_class(main_keymap[key])
            return

    def open_guide_window(self) -> None:
        guide = tk.Toplevel(self.window)
        guide.title("GPR Class Guide")
        guide.geometry("800x650")
        guide.configure(bg="#1e1e1e")

        txt = ScrolledText(guide, wrap=tk.WORD, font=("Consolas", 10), bg="#1e1e1e", fg="white")
        txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        txt.insert(tk.END, CLASS_GUIDE_TEXT)
        txt.config(state=tk.DISABLED)

    def update_class_counts(self) -> None:
        counts: Dict[str, int] = {}
        for class_path in self.classified.values():
            counts[class_path] = counts.get(class_path, 0) + 1

        if not counts:
            self.class_count_label.config(text="No labels yet")
            return

        summary = " | ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        self.class_count_label.config(text=summary)

    def apply_to_dataset(self) -> None:
        if not self.classified:
            messagebox.showwarning("No labels", "No classified images to apply yet.")
            return

        self.save_progress()
        moved, skipped = apply_classifications_to_dataset(self.staging_dir, self.dataset_dir, self.classified)
        messagebox.showinfo(
            "Applied",
            f"Moved: {moved}\nSkipped: {skipped}\n\nSaved under: {self.dataset_dir}",
        )

    def show_image(self) -> None:
        if self.current_idx >= len(self.images):
            messagebox.showinfo("Complete", f"All {len(self.images)} images classified!")
            self.save_and_quit()
            return

        img_path = self.images[self.current_idx]

        # Check if already classified
        if img_path.name in self.classified:
            self.current_idx += 1
            self.show_image()
            return

        # Load and display image
        try:
            img = Image.open(img_path)
            img.thumbnail((900, 600), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=photo)
            self.image_label.image = photo
        except Exception as e:
            self.image_label.config(text=f"Error loading image: {e}", fg="red")

        # Update labels
        self.filename_label.config(text=f"📄 {img_path.name}")
        self.info_label.config(text="Select class (buttons or 1-5) →")

        # Hide subclass frame
        self.subclass_frame.pack_forget()

        self.progress_label.config(
            text=f"Progress: {self.current_idx}/{len(self.images)}"
        )
        self.update_class_counts()

    def select_class(self, cls: str) -> None:
        if cls == "miscellaneous":
            self.subclass_frame.pack(fill=tk.X, padx=10, pady=5)
            self.info_label.config(text="Select sub-class (buttons or 1-5) →")
        else:
            img_path = self.images[self.current_idx]
            self.classified[img_path.name] = cls
            self.save_progress()
            self.current_idx += 1
            self.show_image()

    def select_subclass(self, sub: str) -> None:
        img_path = self.images[self.current_idx]
        self.classified[img_path.name] = f"miscellaneous/{sub}"
        self.save_progress()
        self.current_idx += 1
        self.show_image()

    def skip_image(self) -> None:
        self.current_idx += 1
        self.show_image()

    def prev_image(self) -> None:
        if self.current_idx > 0:
            self.current_idx -= 1
            # Remove from classified if it was
            if self.current_idx < len(self.images):
                img_name = self.images[self.current_idx].name
                self.classified.pop(img_name, None)
                self.save_progress()
            self.show_image()

    def save_and_quit(self) -> None:
        self.save_progress()
        if self.classified:
            print(f"\n✅ Classified {len(self.classified)} images")
        self.window.quit()


def cli_classifier(staging_dir: Path, dataset_dir: Path) -> None:
    """Fallback text-based classifier."""
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = sorted([
        f for f in staging_dir.iterdir()
        if f.is_file() and f.suffix.lower() in image_exts
    ])

    if not images:
        print("❌ No images in staging directory")
        return

    print(f"Found {len(images)} images. GUI not available, using text mode.")
    print("(Tip: Install tkinter for visual GUI: pip install pillow)")

    for i, img_path in enumerate(images, 1):
        print(f"\n[{i}/{len(images)}] {img_path.name}")
        print("Classes:")
        for j, cls in enumerate(MAIN_CLASSES, 1):
            print(f"  {j}: {cls}")
        print("  0: Skip")

        choice = input("Enter number: ").strip()
        if choice == "0":
            continue
        try:
            cls_idx = int(choice) - 1
            if 0 <= cls_idx < len(MAIN_CLASSES):
                cls = MAIN_CLASSES[cls_idx]
                if cls == "miscellaneous":
                    print("Sub-classes:")
                    for j, sub in enumerate(SUB_CLASSES, 1):
                        print(f"    {j}: {sub}")
                    sub_choice = input("  Enter sub-class number: ").strip()
                    try:
                        sub_idx = int(sub_choice) - 1
                        if 0 <= sub_idx < len(SUB_CLASSES):
                            sub = SUB_CLASSES[sub_idx]
                            class_path = f"miscellaneous/{sub}"
                            print(f"  ✅ {class_path}")
                    except ValueError:
                        pass
                else:
                    print(f"  ✅ {cls}")
        except ValueError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive GPR image classifier")
    parser.add_argument("--staging", type=Path, default=Path("staging"),
                        help="Staging directory with images")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"),
                        help="Target dataset directory")
    parser.add_argument("--source", nargs="+", type=Path,
                        help="Optional source folders to import into staging before GUI opens")
    parser.add_argument("--text-mode", action="store_true",
                        help="Force text-based classifier (no GUI)")

    args = parser.parse_args()

    args.staging.mkdir(parents=True, exist_ok=True)

    if args.source:
        print("📥 Importing source folders into staging...")
        imported = import_sources_to_staging(args.source, args.staging)
        print(f"✅ Imported {imported} new images into: {args.staging}")

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    has_images = any(
        p.is_file() and p.suffix.lower() in image_exts
        for p in args.staging.iterdir()
    )
    if not has_images:
        print(f"❌ No images found in staging directory: {args.staging}")
        print("Use --source to import images directly into GUI workflow.")
        return

    if HAS_GUI and not args.text_mode:
        print("🎨 Starting Visual Classifier with GUI...\n")
        classifier = GUIClassifier(args.staging, args.dataset)
        classifier.window.mainloop()
        print("Thank you for classifying!")
    else:
        if not HAS_GUI:
            print("⚠ GUI libraries not available. Using text mode.")
            print("Install tkinter and pillow for visual interface:")
            print("  pip install pillow")
        cli_classifier(args.staging, args.dataset)


if __name__ == "__main__":
    main()
