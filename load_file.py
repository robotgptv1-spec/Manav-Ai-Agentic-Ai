import PyPDF2 as pd
def load_pdf(file_path:str):
    text =''
    pages = pd.PdfReader(stream=file_path)
    for page in pages.pages:
        text += page.extract_text()
    return text        
# text = load_pdf("ManiKumar_InternshalaResume (1).pdf")
# print(text)