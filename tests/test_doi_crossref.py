"""
Tests for CrossRef DOI verification (_check_doi_crossref and
_suggest_doi_from_title).  All network calls are mocked – zero real HTTP
requests are made.
"""

import unittest
from unittest.mock import MagicMock, patch

import requests

from verify_citations.verifier import CitationVerifier


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_response(status_code: int, json_data=None) -> MagicMock:
    """Create a minimal mock requests.Response."""
    mock = MagicMock()
    mock.status_code = status_code
    if json_data is not None:
        mock.json.return_value = json_data
    return mock


def _cr_works_response(title: str, year: int = None, volume: str = None,
                        journal: str = None) -> dict:
    """Build a minimal CrossRef works/{doi} response body."""
    msg: dict = {'title': [title]}
    if year is not None:
        msg['issued'] = {'date-parts': [[year]]}
    if volume is not None:
        msg['volume'] = volume
    if journal is not None:
        msg['container-title'] = [journal]
    return {'message': msg}


def _cr_search_response(items: list) -> dict:
    """Build a minimal CrossRef works?query.title=... response body."""
    return {'message': {'items': items}}


# ---------------------------------------------------------------------------
# TestDoiCorrect
# ---------------------------------------------------------------------------

class TestDoiCorrect(unittest.TestCase):
    """DOI exists and title matches – should return True."""

    def setUp(self):
        self.verifier = CitationVerifier()

    def test_exact_title_match(self):
        entry = {
            'doi': '10.1000/xyz123',
            'title': 'Attention Is All You Need',
            'year': '2017',
        }
        cr_body = _cr_works_response('Attention Is All You Need', year=2017)
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, cr_body)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertTrue(result)
        self.assertIn('✓', msg)
        self.assertIsNone(details)

    def test_latex_braces_in_title(self):
        """Curly braces in BibTeX title should be stripped before comparison."""
        entry = {
            'doi': '10.1000/abc999',
            'title': '{BERT}: Pre-training of Deep Bidirectional Transformers',
        }
        cr_body = _cr_works_response(
            'BERT: Pre-training of Deep Bidirectional Transformers'
        )
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, cr_body)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertTrue(result)
        self.assertIn('✓', msg)

    def test_minor_punctuation_difference(self):
        """Normalization should absorb minor punctuation differences."""
        entry = {
            'doi': '10.1145/1234567',
            'title': 'Deep Learning: Methods and Applications',
        }
        cr_body = _cr_works_response('Deep Learning - Methods and Applications')
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, cr_body)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertTrue(result)


# ---------------------------------------------------------------------------
# TestDoiWrong
# ---------------------------------------------------------------------------

class TestDoiWrong(unittest.TestCase):
    """
    Three real-world cases where the BibTeX DOI points to a completely
    different paper.  Each test asserts:
      - doi_correct is False
      - details['suggested_doi'] equals the known correct DOI
    """

    def setUp(self):
        self.verifier = CitationVerifier()

    def _run_wrong_doi_case(self, entry, wrong_paper_title, correct_doi,
                             correct_paper_title):
        """
        Mock sequence:
          call 1 – works/{wrong_doi}  → returns wrong_paper_title
          call 2 – works?query.title  → returns correct_doi/correct_paper_title
        """
        wrong_body = _cr_works_response(wrong_paper_title)
        search_body = _cr_search_response([
            {'title': [correct_paper_title], 'DOI': correct_doi},
        ])
        responses = [_mock_response(200, wrong_body),
                     _mock_response(200, search_body)]
        with patch.object(self.verifier, '_make_request_with_retry',
                          side_effect=responses):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)
        return result, msg, details, logs

    def test_briani2007_wrong_doi(self):
        """
        Wrong DOI  10.1007/s10092-007-0128-3
        Correct DOI 10.1007/s10092-007-0128-x
        """
        entry = {
            'ID': 'Briani2007',
            'doi': '10.1007/s10092-007-0128-3',
            'title': 'Convergence of Numerical Schemes for the Hamilton-Jacobi Equation',
            'year': '2007',
        }
        result, msg, details, logs = self._run_wrong_doi_case(
            entry,
            wrong_paper_title='Stochastic optimal control and the Hamilton-Bellman equation',
            correct_doi='10.1007/s10092-007-0128-x',
            correct_paper_title='Convergence of Numerical Schemes for the Hamilton-Jacobi Equation',
        )

        self.assertFalse(result)
        self.assertIn('💡', msg)
        self.assertIsNotNone(details)
        self.assertEqual(details['suggested_doi'], '10.1007/s10092-007-0128-x')

    def test_hong_wrong_doi(self):
        """
        Wrong DOI  10.3982/ECTA19045
        Correct DOI 10.3982/ECTA20442
        """
        entry = {
            'ID': 'Hong2023',
            'doi': '10.3982/ECTA19045',
            'title': 'Identification and Estimation of Average Causal Effects in Models with Instrumental Variables',
            'year': '2023',
        }
        result, msg, details, logs = self._run_wrong_doi_case(
            entry,
            wrong_paper_title='Robust Bayesian Inference for Set-Identified Parameters',
            correct_doi='10.3982/ECTA20442',
            correct_paper_title='Identification and Estimation of Average Causal Effects in Models with Instrumental Variables',
        )

        self.assertFalse(result)
        self.assertIsNotNone(details)
        self.assertEqual(details['suggested_doi'], '10.3982/ECTA20442')
        self.assertFalse(details['title_match'])

    def test_duarte_wrong_doi(self):
        """
        Wrong DOI  10.1093/rfs/hhae008
        Correct DOI 10.1093/rfs/hhae043
        """
        entry = {
            'ID': 'Duarte2024',
            'doi': '10.1093/rfs/hhae008',
            'title': 'Measuring Racial Discrimination in Mortgage Lending',
            'year': '2024',
        }
        result, msg, details, logs = self._run_wrong_doi_case(
            entry,
            wrong_paper_title='Machine Learning Methods for Estimating Heterogeneous Causal Effects',
            correct_doi='10.1093/rfs/hhae043',
            correct_paper_title='Measuring Racial Discrimination in Mortgage Lending',
        )

        self.assertFalse(result)
        self.assertIsNotNone(details)
        self.assertEqual(details['suggested_doi'], '10.1093/rfs/hhae043')


# ---------------------------------------------------------------------------
# TestDoiMetadataWarnings
# ---------------------------------------------------------------------------

class TestDoiMetadataWarnings(unittest.TestCase):
    """
    When the title matches but year / volume / journal differ, doi_correct
    should still be True (the DOI is correct; only the BibTeX metadata is off).
    """

    def setUp(self):
        self.verifier = CitationVerifier()

    def test_year_mismatch_doi_still_true(self):
        entry = {
            'doi': '10.1145/1234567',
            'title': 'ImageNet Large Scale Visual Recognition Challenge',
            'year': '2014',
        }
        # CrossRef says 2015
        cr_body = _cr_works_response(
            'ImageNet Large Scale Visual Recognition Challenge', year=2015
        )
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, cr_body)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertTrue(result)
        self.assertIsNotNone(details)
        mismatches = details['metadata_mismatches']
        self.assertTrue(any(f == 'year' for f, _, _ in mismatches))

    def test_volume_mismatch_doi_still_true(self):
        entry = {
            'doi': '10.1145/1234568',
            'title': 'Support-vector networks',
            'volume': '20',
            'journal': 'Machine Learning',
        }
        cr_body = _cr_works_response(
            'Support-vector networks', volume='21', journal='Machine Learning'
        )
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, cr_body)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertTrue(result)
        mismatches = details['metadata_mismatches']
        self.assertTrue(any(f == 'volume' for f, _, _ in mismatches))

    def test_journal_mismatch_doi_still_true(self):
        entry = {
            'doi': '10.1145/1234569',
            'title': 'A training algorithm for optimal margin classifiers',
            'journal': 'Computational Learning Theory',
        }
        cr_body = _cr_works_response(
            'A training algorithm for optimal margin classifiers',
            journal='Proceedings of the Fifth Annual Workshop on COLT'
        )
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, cr_body)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertTrue(result)
        mismatches = details['metadata_mismatches']
        self.assertTrue(any(f == 'journal' for f, _, _ in mismatches))

    def test_multiple_metadata_mismatches_doi_still_true(self):
        entry = {
            'doi': '10.1145/9999',
            'title': 'Dropout: A Simple Way to Prevent Neural Networks from Overfitting',
            'year': '2013',
            'volume': '14',
        }
        cr_body = _cr_works_response(
            'Dropout: A Simple Way to Prevent Neural Networks from Overfitting',
            year=2014, volume='15'
        )
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, cr_body)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertTrue(result)
        self.assertEqual(len(details['metadata_mismatches']), 2)


# ---------------------------------------------------------------------------
# TestDoiEdgeCases
# ---------------------------------------------------------------------------

class TestDoiEdgeCases(unittest.TestCase):

    def setUp(self):
        self.verifier = CitationVerifier()

    # ---- bogus / missing DOI values (tested via verify_citation) -----------

    def test_no_doi_field(self):
        """Entry without a doi field – doi_correct stays None."""
        entry = {'ID': 'NoDoi', 'title': 'Some Paper', 'author': 'Smith, J'}
        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])):
            result = self.verifier.verify_citation(entry)
        self.assertIsNone(result['checks']['doi_correct'])

    def test_empty_doi_field(self):
        """Empty doi string – doi_correct stays None."""
        entry = {'ID': 'EmptyDoi', 'title': 'Some Paper', 'doi': ''}
        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])):
            result = self.verifier.verify_citation(entry)
        self.assertIsNone(result['checks']['doi_correct'])

    def test_mimeo_doi_warning(self):
        """doi='mimeo' should produce a warning message, not run CrossRef."""
        entry = {'ID': 'Mimeo', 'title': 'Working Paper', 'doi': 'mimeo'}
        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])), \
             patch.object(self.verifier, '_make_request_with_retry') as mock_req:
            result = self.verifier.verify_citation(entry)

        # CrossRef should NOT have been called
        mock_req.assert_not_called()
        self.assertIsNone(result['checks']['doi_correct'])
        warning_msgs = [m for m in result['messages'] if 'non-standard' in m]
        self.assertTrue(len(warning_msgs) > 0)

    def test_na_doi_warning(self):
        """doi='N/A' (case-insensitive) should produce a warning message."""
        entry = {'ID': 'NA', 'title': 'Some Paper', 'doi': 'N/A'}
        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])), \
             patch.object(self.verifier, '_make_request_with_retry') as mock_req:
            result = self.verifier.verify_citation(entry)

        mock_req.assert_not_called()
        warning_msgs = [m for m in result['messages'] if 'non-standard' in m]
        self.assertTrue(len(warning_msgs) > 0)

    # ---- HTTP / network errors in _check_doi_crossref ----------------------

    def test_doi_404(self):
        """CrossRef 404 → doi_correct is False."""
        entry = {'doi': '10.9999/does-not-exist', 'title': 'Ghost Paper'}
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(404)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertFalse(result)
        self.assertIn('not found', msg)
        self.assertIsNone(details)

    def test_doi_429_rate_limited(self):
        """CrossRef 429 → doi_correct is None (transient, not a hard failure)."""
        entry = {'doi': '10.1000/abc', 'title': 'Some Paper'}
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(429)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertIsNone(result)
        self.assertIn('rate limited', msg.lower())

    def test_network_error(self):
        """ConnectionError → doi_correct is None."""
        entry = {'doi': '10.1000/abc', 'title': 'Some Paper'}
        with patch.object(self.verifier, '_make_request_with_retry',
                          side_effect=requests.exceptions.ConnectionError('offline')):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertIsNone(result)
        self.assertIn('Could not verify', msg)

    def test_unexpected_status_code(self):
        """Non-200/404/429 status → doi_correct is None."""
        entry = {'doi': '10.1000/abc', 'title': 'Some Paper'}
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(503)):
            result, msg, details, logs = self.verifier._check_doi_crossref(entry)

        self.assertIsNone(result)
        self.assertIn('503', msg)


# ---------------------------------------------------------------------------
# TestDoiSuggestion
# ---------------------------------------------------------------------------

class TestDoiSuggestion(unittest.TestCase):
    """Unit tests for _suggest_doi_from_title."""

    def setUp(self):
        self.verifier = CitationVerifier()

    def test_correct_suggestion_returned(self):
        """Best-matching item above threshold → its DOI is returned."""
        search_body = _cr_search_response([
            {'title': ['Attention Is All You Need'], 'DOI': '10.48550/arXiv.1706.03762'},
            {'title': ['Totally different topic here'], 'DOI': '10.9999/other'},
        ])
        logs = []
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, search_body)):
            doi = self.verifier._suggest_doi_from_title(
                'Attention Is All You Need', logs
            )

        self.assertEqual(doi, '10.48550/arXiv.1706.03762')
        self.assertTrue(any('💡' in log for log in logs))

    def test_no_match_returns_none(self):
        """All results below threshold → None returned."""
        search_body = _cr_search_response([
            {'title': ['Quantum Field Theory in Curved Spacetime'], 'DOI': '10.1234/qft'},
        ])
        logs = []
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, search_body)):
            doi = self.verifier._suggest_doi_from_title('Machine learning survey', logs)

        self.assertIsNone(doi)

    def test_empty_results_returns_none(self):
        """CrossRef returns empty items list → None."""
        search_body = _cr_search_response([])
        logs = []
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, search_body)):
            doi = self.verifier._suggest_doi_from_title('Any title', logs)

        self.assertIsNone(doi)

    def test_network_error_returns_none(self):
        """Network failure during suggestion search → None, no exception raised."""
        logs = []
        with patch.object(self.verifier, '_make_request_with_retry',
                          side_effect=requests.exceptions.Timeout()):
            doi = self.verifier._suggest_doi_from_title('Some Title', logs)

        self.assertIsNone(doi)
        self.assertTrue(any('Error' in log for log in logs))

    def test_non_200_search_response_returns_none(self):
        """CrossRef search returns non-200 → None."""
        logs = []
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(500)):
            doi = self.verifier._suggest_doi_from_title('Some title', logs)

        self.assertIsNone(doi)

    def test_best_match_chosen_among_multiple(self):
        """When multiple items match, the highest-similarity one wins."""
        search_body = _cr_search_response([
            {'title': ['Attention and Transformers'], 'DOI': '10.1/partial'},
            {'title': ['Attention Is All You Need'], 'DOI': '10.1/exact'},
        ])
        logs = []
        with patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(200, search_body)):
            doi = self.verifier._suggest_doi_from_title(
                'Attention Is All You Need', logs
            )

        self.assertEqual(doi, '10.1/exact')


# ---------------------------------------------------------------------------
# TestDoiIntegration
# ---------------------------------------------------------------------------

class TestDoiIntegration(unittest.TestCase):
    """
    End-to-end tests through verify_citation() to verify the doi_correct
    check is wired up correctly in the overall result dict.
    """

    def setUp(self):
        self.verifier = CitationVerifier()

    def _verify_with_doi_mock(self, entry, doi_response_body,
                               suggestion_body=None):
        """
        Patch _check_findable_online to return (False, None, []) so metadata
        check is skipped.  Patch _make_request_with_retry with the CrossRef
        response(s) needed for the DOI check.
        """
        responses = [_mock_response(200, doi_response_body)]
        if suggestion_body is not None:
            responses.append(_mock_response(200, suggestion_body))

        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])), \
             patch.object(self.verifier, '_make_request_with_retry',
                          side_effect=responses):
            return self.verifier.verify_citation(entry)

    def test_doi_correct_key_present_in_checks(self):
        """doi_correct must always appear in result['checks']."""
        entry = {'ID': 'X', 'title': 'A Paper', 'doi': '10.1/abc'}
        cr_body = _cr_works_response('A Paper')
        result = self._verify_with_doi_mock(entry, cr_body)
        self.assertIn('doi_correct', result['checks'])

    def test_verified_doi_sets_doi_correct_true(self):
        entry = {
            'ID': 'Good',
            'title': 'Generative Adversarial Networks',
            'doi': '10.1145/3422622',
        }
        cr_body = _cr_works_response('Generative Adversarial Networks')
        result = self._verify_with_doi_mock(entry, cr_body)
        self.assertTrue(result['checks']['doi_correct'])

    def test_wrong_doi_sets_doi_correct_false(self):
        entry = {
            'ID': 'Wrong',
            'title': 'Variational Autoencoders',
            'doi': '10.9999/wrong',
        }
        wrong_body = _cr_works_response('Completely Unrelated Paper About Biology')
        search_body = _cr_search_response([
            {'title': ['Variational Autoencoders'], 'DOI': '10.9999/correct'}
        ])
        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])), \
             patch.object(self.verifier, '_make_request_with_retry',
                          side_effect=[_mock_response(200, wrong_body),
                                       _mock_response(200, search_body)]):
            result = self.verifier.verify_citation(entry)

        self.assertFalse(result['checks']['doi_correct'])
        self.assertEqual(result['status'], 'issues_found')

    def test_bogus_doi_keeps_doi_correct_none(self):
        """'mimeo' DOI value → doi_correct stays None, no CrossRef request."""
        entry = {'ID': 'BogusEntry', 'title': 'Working Paper', 'doi': 'mimeo'}
        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])), \
             patch.object(self.verifier, '_make_request_with_retry') as mock_req:
            result = self.verifier.verify_citation(entry)

        mock_req.assert_not_called()
        self.assertIsNone(result['checks']['doi_correct'])

    def test_bogus_doi_warning_in_messages(self):
        """'mimeo' DOI should surface a ⚠ warning in result messages."""
        entry = {'ID': 'BogusEntry2', 'title': 'A Paper', 'doi': 'mimeo'}
        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])), \
             patch.object(self.verifier, '_make_request_with_retry'):
            result = self.verifier.verify_citation(entry)

        warning_msgs = [m for m in result['messages'] if 'non-standard' in m]
        self.assertTrue(len(warning_msgs) >= 1)

    def test_404_doi_causes_issues_found(self):
        """CrossRef 404 → doi_correct=False → overall status issues_found."""
        entry = {'ID': 'NotInCR', 'title': 'Phantom Paper', 'doi': '10.9999/ghost'}
        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])), \
             patch.object(self.verifier, '_make_request_with_retry',
                          return_value=_mock_response(404)):
            result = self.verifier.verify_citation(entry)

        self.assertFalse(result['checks']['doi_correct'])
        self.assertEqual(result['status'], 'issues_found')

    def test_crossref_mailto_passed_to_verifier(self):
        """crossref_mailto flows from __init__ to requests via User-Agent header."""
        verifier = CitationVerifier(crossref_mailto='test@example.com')
        self.assertEqual(verifier.crossref_mailto, 'test@example.com')

    def test_suggested_doi_stored_in_doi_details(self):
        """When title mismatches, suggested_doi should appear in result['doi_details']."""
        entry = {
            'ID': 'HasSuggestion',
            'title': 'Long Short-Term Memory',
            'doi': '10.9999/wrong',
        }
        wrong_body = _cr_works_response('Recurrent Neural Networks for Sequence Modelling')
        search_body = _cr_search_response([
            {'title': ['Long Short-Term Memory'], 'DOI': '10.1162/neco.1997.9.8.1735'}
        ])
        with patch.object(self.verifier, '_check_findable_online',
                          return_value=(False, None, [])), \
             patch.object(self.verifier, '_make_request_with_retry',
                          side_effect=[_mock_response(200, wrong_body),
                                       _mock_response(200, search_body)]):
            result = self.verifier.verify_citation(entry)

        self.assertIn('doi_details', result)
        self.assertEqual(
            result['doi_details']['suggested_doi'],
            '10.1162/neco.1997.9.8.1735'
        )


if __name__ == '__main__':
    unittest.main()
