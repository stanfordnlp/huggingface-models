"""
This script pushes the stanza models to one huggingface repo per language, and tags each upload with its model version.

Generously provided by Omar Sanseviero

huggingface-cli login
python hugging_stanza.py [--version <version>] [--input_dir <models_path>] [lang ...]

The models come from the output directory of
stanza.resources.prepare_resources: input_dir/version if that exists,
otherwise input_dir.  Each language's resources.json entry there has a
model_version, such as 1.16.0 at the release or 1.16.0.2 after two
updates, and the upload is tagged v<model_version>.

A language needs uploading when its model_version is not the one in
the published resources.json, the one users currently download.  With
no languages given, all of those are uploaded.  A published version's
tag is never moved, since users download from it.  A version which
isn't published yet, such as a release being prepared, can be uploaded
again, which moves its tag to the new upload.

Before anything is uploaded, every model file and default.zip is
checked against its md5 in resources.json, so a damaged file stops the
upload instead of reaching users as an md5 error.  A file which
prepare_resources recorded in its cache, and whose size and mtime are
unchanged since, uses the md5 recorded there.  --rehash reads every
file instead, which for a whole release can take as long as copying
the models did.  Only the files
listed in resources.json are uploaded, and any other .pt file in the
repo is deleted, so each tag has exactly that version's models.

Once the uploads are done, publish resources.json by copying it to
stanza-resources as resources_<version>.json

--delete_revision_tags deletes the tags of updates to the release,
such as v1.16.0.1 and v1.16.0.2 for 1.16.0, on each language's repo,
which is useful when rebuilding every model before a release.  The
release tag itself, v1.16.0, is never deleted, and neither is any tag
which the resources.json being uploaded or the published resources.json
still uses, as a model_version or in revisions.  To delete the tags
left over from a rebuild before the release, use it together with
--published_resources none, and --dry_run first to see what it would delete.
"""

import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

from stanza import __resources_version__
from stanza.models.common.constant import lcode2lang, lang2lcode
from stanza.resources.prepare_resources import PROCESSORS, OutputCache, default_published_resources, load_published_resources, stat_signature, versions_to_tag

from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError

EXTRA_TEXT = {
    "de": """
##External data

The German lemmatizer's dictionary includes entries derived from German Wiktionary (https://de.wiktionary.org/), by the Wiktionary contributors. Those entries are licensed under the Creative Commons Attribution-ShareAlike 4.0 license (https://creativecommons.org/licenses/by-sa/4.0/). A description of the modifications is at https://stanfordnlp.github.io/stanza/combined_models.html#german-wiktionary

The converted entries are at https://github.com/stanfordnlp/handparsed-treebank/tree/master/german-lemmas-wiki
    """,
    "en": """
## External data

The English lemmatizer's dictionary includes entries derived from the
SPECIALIST Lexicon (SPECIALIST NLP Tools, release 2026),
a United States Government product of the National Library of Medicine.
Those entries are subject to the SPECIALIST NLP Tools Terms and
Conditions, reproduced with a description of the modifications at
https://stanfordnlp.github.io/stanza/combined_models.html#specialist-lexicon

https://lhncbc.nlm.nih.gov/LSG/Projects/lexicon/current/web/release/2026.html
""",
    "sl": """
## External data

The Slovenian lemmatizer's dictionary includes entries derived from the Morphological Lexicon of Slovene Sloleks 3.1 (Čibej, Gantar, Dobrovoljc, Krek, Holozan, Erjavec, Romih, Arhar Holdt, Krsnik, and Robnik-Šikonja, 2026, Slovenian language resource repository CLARIN.SI, http://hdl.handle.net/11356/2080). Those entries are licensed under the Creative Commons Attribution-ShareAlike 4.0 license (https://creativecommons.org/licenses/by-sa/4.0/). A description of the modifications is at https://stanfordnlp.github.io/stanza/combined_models.html#sloleks
    """,
    }

MD5_CHUNK_SIZE = 16 * 1024 * 1024

def get_model_card(lang, model_version):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    full_lang = lcode2lang.get(lang, None)
    short_lang = lang2lcode.get(lang, lang)
    short_lang = short_lang.split("-")[0]
    lang_text = f"{full_lang} ({lang})" if full_lang else lang
    extra_text = EXTRA_TEXT.get(lang, "")
    model_card = """---
tags:
- stanza
- token-classification
library_name: stanza
language: {short_lang}
license: apache-2.0
---
# Stanza model for {lang_text}
Stanza is a collection of accurate and efficient tools for the linguistic analysis of many human languages. Starting from raw text to syntactic analysis and entity recognition, Stanza brings state-of-the-art NLP models to languages of your choosing.
Find more about it in [our website](https://stanfordnlp.github.io/stanza) and our [GitHub repository](https://github.com/stanfordnlp/stanza).

{extra_text}

Model version {model_version}, tagged v{model_version} in this repo

This card and repo were automatically prepared with `hugging_stanza.py` in the `stanfordnlp/huggingface-models` repo

Last updated {now} UTC
""".format(short_lang=short_lang, lang_text=lang_text, now=now, extra_text=extra_text, model_version=model_version)
    return model_card

def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input_dir', type=str, default="/u/nlp/software/stanza/models/", help='Directory for loading the stanza models.  Will first try input_dir + version, if that exists')
    parser.add_argument('--version', type=str, default=__resources_version__, help='Version of stanza models to upload.  Defaults to the resources version of the installed stanza')
    parser.add_argument('--published_resources', type=str, default=None, help='The resources.json users currently download: a path, a URL, or "none" before the first release.  Defaults to the stanza-resources main branch')
    parser.add_argument('--dry_run', action='store_true', default=False, help='Check everything and say what would be uploaded and tagged, without changing anything on huggingface')
    parser.add_argument('--rehash', action='store_true', default=False, help='Compute the md5 of every file, even ones prepare_resources recorded in its cache and which are unchanged since')
    parser.add_argument('--delete_revision_tags', action='store_true', default=False, help='After uploading, delete the tags of updates to the release, such as v1.16.0.1, on each language\'s repo.  Tags which the local or the published resources.json still uses are kept')
    parser.add_argument('lang', nargs='*', help='List of languages.  Defaults to every language whose model version is not published yet.  With --delete_revision_tags, a published language named here only has its tags cleaned up')
    args = parser.parse_args()
    if args.published_resources is None:
        args.published_resources = default_published_resources(args.version)
    return args

def get_md5(path):
    md5 = hashlib.md5()
    with open(path, 'rb') as fin:
        while True:
            chunk = fin.read(MD5_CHUNK_SIZE)
            if not chunk:
                break
            md5.update(chunk)
    return md5.hexdigest()

def is_model_version_of(model_version, version):
    """
    Whether model_version is version itself or version.N for some N > 0
    """
    if model_version == version:
        return True
    update = model_version[len(version)+1:]
    return model_version.startswith(version + ".") and update.isdigit() and int(update) > 0

def language_files(lang_resources):
    """
    (path in the repo, md5) for each file of a language in resources.json
    """
    files = []
    for processor in PROCESSORS:
        for package, entry in lang_resources.get(processor, {}).items():
            files.append((f"models/{processor}/{package}.pt", entry['md5']))
    if lang_resources.get('default_md5') is not None:
        files.append(("models/default.zip", lang_resources['default_md5']))
    return files

def file_md5(filename, input_dir, cache):
    """
    The md5 of a file, and whether it was computed or taken from the cache

    prepare_resources records the md5, size and mtime of each file it
    writes in its cache.  If the file still has that size and mtime,
    the recorded md5 is used instead of reading the whole file again.
    """
    if cache is not None:
        entry = cache.get(os.path.relpath(filename, input_dir))
        if entry and entry.get('md5') and entry.get('dst_stat') == stat_signature(filename):
            return entry['md5'], False
    return get_md5(filename), True

def check_language(input_dir, lang, lang_resources, version, errors, cache=None):
    """
    Check that every file of the language is present and matches its md5

    cache is the entries of the prepare_resources cache, or None to compute every md5

    Returns the paths to upload, or None if there is a problem, which is added to errors
    """
    model_version = lang_resources.get('model_version')
    if model_version is None:
        errors.append(f"{lang}: no model_version in resources.json.  Rebuild it with the current stanza.resources.prepare_resources")
        return None
    if not is_model_version_of(model_version, version):
        errors.append(f"{lang}: model_version {model_version} is not a version of {version}")
        return None

    src = Path(input_dir) / lang
    paths = []
    ok = True
    num_hashed = 0
    files = language_files(lang_resources)
    print(f"Checking {lang}: {len(files)} file(s)", flush=True)
    for path, md5 in files:
        filename = src / path
        if not filename.exists():
            errors.append(f"{lang}: {filename} is missing")
            ok = False
            continue
        actual_md5, hashed = file_md5(filename, input_dir, cache)
        num_hashed += hashed
        if actual_md5 != md5:
            errors.append(f"{lang}: {filename} has md5 {actual_md5}, but resources.json says {md5}")
            ok = False
            continue
        paths.append(path)
    if num_hashed > 0:
        print(f"  computed the md5 of {num_hashed} file(s) not in the prepare_resources cache or changed since", flush=True)

    unexpected = sorted(str(path.relative_to(src)) for path in src.glob("models/**/*.pt") if str(path.relative_to(src)) not in paths)
    if ok and unexpected:
        print(f"{lang}: not uploading {len(unexpected)} .pt file(s) which are not in resources.json: {' '.join(unexpected)}")
    return paths if ok else None

def used_model_versions(resources, lang):
    """
    The model versions of a language which a resources.json still downloads from

    That is its model_version, its alternate_model_version, and each version in its revisions
    """
    lang_resources = resources.get(lang) if resources else None
    if not isinstance(lang_resources, dict) or 'alias' in lang_resources:
        return set()
    versions = set(lang_resources.get('revisions', {}))
    for key in ('model_version', 'alternate_model_version'):
        if key in lang_resources:
            versions.add(lang_resources[key])
    return versions

def is_revision_tag(tag_name, version):
    """
    Whether a tag is for an update to the release, such as v1.16.0.2 for version 1.16.0, but not v1.16.0 itself
    """
    return tag_name.startswith("v") and tag_name[1:] != version and is_model_version_of(tag_name[1:], version)

def delete_revision_tags(api, langs, resources, published, version, dry_run):
    """
    Delete the revision tags of each language's repo which neither resources nor published still uses
    """
    print()
    print("Looking for revision tags of %s to delete in %d language(s)" % (version, len(langs)))
    num_deleted = 0
    for lang in langs:
        repo_id = "stanfordnlp/stanza-" + lang
        try:
            refs = api.list_repo_refs(repo_id=repo_id)
        except RepositoryNotFoundError:
            print(f"  {lang}: no repo {repo_id}")
            continue
        used = used_model_versions(resources, lang) | used_model_versions(published, lang)
        revision_tags = sorted(tag.name for tag in refs.tags if is_revision_tag(tag.name, version))
        stale = [tag for tag in revision_tags if tag[1:] not in used]
        kept = [tag for tag in revision_tags if tag[1:] in used]
        if kept:
            print(f"  {lang}: keeping {' '.join(kept)}, which resources.json still uses")
        if not stale:
            continue
        print(f"  {lang}: {'would delete' if dry_run else 'deleting'} {' '.join(stale)}")
        for tag in stale:
            if not dry_run:
                api.delete_tag(repo_id=repo_id, tag=tag)
            num_deleted += 1
    print("%s %d revision tag(s)" % ("Would delete" if dry_run else "Deleted", num_deleted))

def push_to_hub():
    args = parse_args()
    input_dir = args.input_dir
    if os.path.exists(input_dir + args.version):
        input_dir = input_dir + args.version
        print("Found directory in %s - using that instead of %s" % (input_dir, args.input_dir))

    with open(os.path.join(input_dir, "resources.json")) as fin:
        resources = json.load(fin)

    # Planning: everything is checked before anything is uploaded
    errors = []
    published = load_published_resources(args.published_resources, errors)
    unpublished = dict(versions_to_tag(resources, published))
    if args.lang:
        langs = args.lang
        for lang in langs:
            if lang not in resources or not isinstance(resources[lang], dict) or 'alias' in resources[lang]:
                errors.append(f"{lang}: not a language in {input_dir}/resources.json")
            elif lang not in unpublished and not args.delete_revision_tags:
                errors.append(f"{lang}: v{resources[lang].get('model_version')} is already published, so its tag can't be moved.  Rebuild with prepare_resources to get a new version")
    else:
        langs = sorted(unpublished)

    cache = None
    if not args.rehash:
        cache = OutputCache(input_dir).entries
        if not cache:
            print("No prepare_resources cache in %s, so the md5 of every file will be computed.  This can take a while" % input_dir)

    uploads = {}
    for lang in langs:
        if lang in resources and lang in unpublished:
            paths = check_language(input_dir, lang, resources[lang], args.version, errors, cache)
            if paths is not None:
                uploads[lang] = paths

    if errors:
        print()
        print("Found %d problem(s).  Nothing has been uploaded." % len(errors))
        for error in errors:
            print("  " + error)
        sys.exit(1)

    # tags are deleted for the languages named, or else for every language in resources.json
    if args.lang:
        delete_langs = args.lang
    else:
        delete_langs = sorted(lang for lang, lang_resources in resources.items()
                              if isinstance(lang_resources, dict) and 'alias' not in lang_resources)

    if uploads:
        print()
        print("Uploading %d language(s):" % len(uploads))
        for lang, paths in uploads.items():
            print(f"  {lang} v{resources[lang]['model_version']}  ({len(paths)} file(s))")
    else:
        print("Every model version in %s is already published.  Nothing to upload" % input_dir)
    if args.dry_run:
        if uploads:
            print("Dry run: nothing uploaded")
        if args.delete_revision_tags:
            delete_revision_tags(HfApi(), delete_langs, resources, published, args.version, dry_run=True)
        return
    if not uploads and not args.delete_revision_tags:
        return

    api = HfApi()
    for lang, paths in uploads.items():
        model_version = resources[lang]['model_version']
        tag_name = "v" + model_version
        print(f"Processing {lang}")
        repo_id = "stanfordnlp/stanza-" + lang
        repo_url = api.create_repo(repo_id=repo_id, exist_ok=True)

        src = Path(input_dir) / lang
        (src / "README.md").write_text(get_model_card(lang, model_version))

        # only the files in resources.json are uploaded, and delete_patterns
        # removes any other .pt file, so the commit has exactly this version's models
        commit = api.upload_folder(repo_id=repo_id, folder_path=src,
                                   commit_message=f"Add models {tag_name}",
                                   allow_patterns=["README.md"] + paths,
                                   delete_patterns="*.pt")

        # an existing tag here is for a version which isn't published yet,
        # such as an earlier upload while preparing a release, so it can move
        refs = api.list_repo_refs(repo_id=repo_id)
        if any(tag.name == tag_name for tag in refs.tags):
            print(f"Moving the unpublished tag {tag_name} to the new upload")
            api.delete_tag(repo_id=repo_id, tag=tag_name)

        api.create_tag(repo_id=repo_id, tag=tag_name, revision=commit.oid, tag_message=f"Stanza models {tag_name}")
        print(f"Tagged commit {commit.oid} as {tag_name}")
        print(f"View your model in:\n  {repo_url}\n\n")

    # after the uploads, so that the new tags exist before the old ones go
    if args.delete_revision_tags:
        delete_revision_tags(api, delete_langs, resources, published, args.version, dry_run=False)

    if uploads:
        print()
        print("All uploads are tagged.  Now publish resources.json by copying")
        print(f"  {os.path.join(input_dir, 'resources.json')}")
        print(f"to stanza-resources as resources_{args.version}.json")

if __name__ == '__main__':
    push_to_hub()
