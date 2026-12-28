import fitz  # PyMuPDF
import os

class Document_prep:
    def __init__(self, path):
        self.path = path
        
    
    def split_pdf(self,pages_per_part=10):
        doc = fitz.open(self.path)
        parts = []
        os.makedirs("data/parts", exist_ok=True)
        for start in range(0, len(doc), pages_per_part):
            part = fitz.open()
            part.insert_pdf(doc, from_page=start, to_page=min(start + pages_per_part, len(doc)) - 1)
            out = f"data/parts/{os.path.basename(self.path)[:-4]}_p{start + 1:04d}.pdf"
            part.save(out)
            parts.append((start + 1, out))          # (first page number, file path)
        return parts