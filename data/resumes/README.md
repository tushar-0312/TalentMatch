# Resume Data Directory

Place your resume PDFs here for ingestion.

## Supported Formats
- PDF (.pdf)
- Word Documents (.docx)
- Text Files (.txt)

## Existing Dataset
Copy resumes from the original project:
```
d:\Coding Ninja\Track 2 - Basics of NLP & RAG\Inclass RAG Hireflow Project\Resume_dataset\Resume_dataset\
```

Or use this command (PowerShell):
```powershell
Copy-Item -Path "d:\Coding Ninja\Track 2 - Basics of NLP & RAG\Inclass RAG Hireflow Project\Resume_dataset\Resume_dataset\*" -Destination ".\data\resumes\" -Recurse
```
