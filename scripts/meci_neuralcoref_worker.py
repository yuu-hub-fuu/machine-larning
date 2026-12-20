import faulthandler
import json
import sys

faulthandler.enable()


def _load_pipeline():
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError('spaCy is not installed in the dedicated coreference environment.') from exc

    try:
        import neuralcoref
    except ImportError as exc:
        raise RuntimeError('neuralcoref is not installed in the dedicated coreference environment.') from exc

    try:
        nlp = spacy.load('en_core_web_sm')
    except Exception as exc:
        raise RuntimeError('spaCy model en_core_web_sm is not available in the dedicated coreference environment.') from exc

    try:
        neuralcoref.add_to_pipe(nlp)
    except AttributeError:
        try:
            coref = neuralcoref.NeuralCoref(nlp.vocab)
            nlp.add_pipe(coref, name='neuralcoref')
        except Exception as exc:
            raise RuntimeError('Failed to attach neuralcoref to the spaCy pipeline.') from exc
    except Exception as exc:
        raise RuntimeError('Failed to attach neuralcoref to the spaCy pipeline.') from exc
    return nlp


def _extract_clusters(doc):
    clusters = []
    for cluster in doc._.coref_clusters:
        mentions = []
        for mention in cluster.mentions:
            mentions.append({
                'start_char': int(mention.start_char),
                'end_char': int(mention.end_char),
                'text': mention.text,
            })
        if len(mentions) > 1:
            clusters.append(mentions)
    return clusters


def main():
    try:
        nlp = _load_pipeline()
        print(json.dumps({'ok': True}), flush=True)
    except Exception as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), flush=True)
        return 1

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            text = request['text']
            doc = nlp(text)
            print(json.dumps({'ok': True, 'clusters': _extract_clusters(doc)}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({'ok': False, 'error': str(exc)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
