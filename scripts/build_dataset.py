"""Build the 3-class manifest (data/processed/manifest.csv) and 3-second clips.   Owner: Afaq

Columns: clip_path, label (speech|music|noise), source_dataset, group_id, split (train|val|test)
group_id = recording/speaker/file id.  ALL clips from one group_id MUST land in the same split.
"""

if __name__ == "__main__":
    raise SystemExit("TODO (Afaq): see docs/guides/Afaq_guide.pdf, section 'Dataset'")
