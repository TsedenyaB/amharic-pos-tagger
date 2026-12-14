"""
Task 4 - Integrated Amharic POS tagger (command line + optional GUI).

It loads the saved parameters from models/ (no retraining), tokenises the input
with the same rules as Task 1 (amharic_text.tokenise), runs Viterbi, and prints
each word with its tag; words mapped to an <UNK> symbol are marked with '*'.

Usage
  python tagger.py "ጉባኤው ዛሬ ተጠናቀቀ ።"          tag one sentence
  python tagger.py                                 interactive prompt (empty line quits)
  python tagger.py --file input.txt                tag every sentence in a UTF-8 file
  python tagger.py --gui                           window with a text box
  python tagger.py --demo                          the 5 demonstration sentences
"""
import argparse
import sys

from config import MODELS, RESULTS
from hmm import HMMTagger
from amharic_text import tokenise, split_sentences

# Five sentences written for the demo (checked not to occur in WIC, see --demo)
DEMO = [
    "ጠቅላይ ሚኒስትሩ ዛሬ በአዲስ አበባ ከባለሀብቶች ጋር ተወያዩ ።",
    "የትምህርት ሚኒስቴር አዲስ የስርአተ ትምህርት ፖሊሲ ማዘጋጀቱን አስታወቀ ።",
    "በክልሉ የጣለው ከባድ ዝናብ በሰብል ላይ ጉዳት አደረሰ ።",
    "ኢትዮጵያ በአትሌቲክስ ውድድር ሁለት የወርቅ ሜዳሊያ አገኘች ።",
    "የስማርት ስልክ ተጠቃሚዎች ቁጥር በፍጥነት እየጨመረ ነው ።",
]


def tag_text(model, text):
    """Return [[(word, tag, is_unknown, symbol), ...] per sentence]."""
    out = []
    for sent in split_sentences(tokenise(text, model.homophones)):
        tags = model.tag(sent)
        out.append([(w, t, not model.is_known(w), model.symbol(w)) for w, t in zip(sent, tags)])
    return out


def format_result(result):
    lines = []
    for i, sent in enumerate(result, 1):
        if len(result) > 1:
            lines.append(f"-- sentence {i}")
        width = max(len(w) for w, *_ in sent) + 2
        for w, t, unk, sym in sent:
            mark = f"  * {sym}" if unk else ""
            lines.append(f"{w:<{width}} {t:<7}{mark}")
    lines.append("(* = unknown word, mapped to the <UNK> symbol shown)")
    return "\n".join(lines)


def run_gui(model):
    import tkinter as tk
    from tkinter import ttk, font

    root = tk.Tk()
    root.title("Amharic HMM POS tagger")
    families = set(font.families())
    fam = next((f for f in ("Nyala", "Ebrima", "Abyssinica SIL", "Noto Sans Ethiopic") if f in families), None)
    f = (fam, 13) if fam else None

    tk.Label(root, text="Amharic text:").pack(anchor="w", padx=8, pady=(8, 0))
    box = tk.Text(root, height=4, width=80, font=f)
    box.pack(fill="x", padx=8)
    box.insert("1.0", DEMO[0])
    tree = ttk.Treeview(root, columns=("word", "tag", "unk"), show="headings", height=18)
    for c, w in (("word", 300), ("tag", 100), ("unk", 200)):
        tree.heading(c, text={"word": "Word", "tag": "Predicted tag", "unk": "<UNK> symbol"}[c])
        tree.column(c, width=w)
    if f:
        ttk.Style().configure("Treeview", font=f, rowheight=26)
    tree.tag_configure("unk", background="#fff2cc")

    def do_tag(*_):
        tree.delete(*tree.get_children())
        for i, sent in enumerate(tag_text(model, box.get("1.0", "end"))):
            if i:
                tree.insert("", "end", values=("", "", ""))
            for w, t, unk, sym in sent:
                tree.insert("", "end", values=(w, t, sym if unk else ""), tags=("unk",) if unk else ())

    tk.Button(root, text="Tag", command=do_tag).pack(anchor="w", padx=8, pady=4)
    tree.pack(fill="both", expand=True, padx=8, pady=(0, 8))
    tk.Label(root, text=f"model: alpha={model.alpha}, k={model.k}, unk={model.unk_mode}, "
                        f"|T|={len(model.tags)}, |V|={len(model.vocab)}  —  yellow rows = unknown words"
             ).pack(anchor="w", padx=8, pady=(0, 8))
    root.bind("<Control-Return>", do_tag)
    do_tag()
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description="Amharic HMM/Viterbi POS tagger")
    ap.add_argument("text", nargs="*", help="sentence(s) to tag")
    ap.add_argument("--file", help="UTF-8 text file to tag")
    ap.add_argument("--gui", action="store_true", help="open the graphical interface")
    ap.add_argument("--demo", action="store_true", help="tag the 5 demonstration sentences")
    ap.add_argument("--model", default=str(MODELS), help="folder with saved parameters")
    args = ap.parse_args()

    model = HMMTagger.load(args.model)                     # no retraining
    if args.gui:
        return run_gui(model)
    if args.demo:
        import pandas as pd
        wic = set(pd.read_csv(RESULTS.parent / "data" / "processed" / "all.tsv", sep="\t", dtype=str,
                              keep_default_na=False, quoting=3)
                  .groupby("sent_id").word.apply(" ".join))
        report = []
        for s in DEMO:
            in_wic = " ".join(tokenise(s)) in wic
            block = f"\n>>> {s}   (in WIC: {'yes' if in_wic else 'no'})\n" + format_result(tag_text(model, s))
            print(block)
            report.append(block)
        (RESULTS / "task4_demo_output.txt").write_text("\n".join(report), encoding="utf-8")
        return
    if args.file:
        print(format_result(tag_text(model, open(args.file, encoding="utf-8").read())))
        return
    if args.text:
        print(format_result(tag_text(model, " ".join(args.text))))
        return
    print("Type an Amharic sentence (empty line to quit).")
    for line in sys.stdin:
        if not line.strip():
            break
        print(format_result(tag_text(model, line)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    main()
