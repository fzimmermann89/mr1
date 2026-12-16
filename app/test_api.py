"""Authenticated app API operations after routing."""

import unittest
from unittest.mock import patch

from server import JOBS, App, create_draft, process, read_draft


class DraftTest(unittest.TestCase):
    """Cover snapshot lifecycle and inspection before reconstruction."""

    def setUp(self) -> None:
        """Use a fresh store for each test."""
        self.project = {'entry': 'scan.py', 'files': {'scan.py': 'from params import x', 'params.py': 'x=2'}}
        store = patch('server._drafts', {})
        store.start()
        self.addCleanup(store.stop)

    def test_snapshot(self) -> None:
        """No Python runs until an explicit inspection."""
        with patch('server.run') as worker:
            link = process('/api/drafts', self.project, 'https://app.example:8443')
            self.assertEqual(link['url'], 'https://app.example:8443/#draft=' + link['draft'])
            self.assertEqual(process('/api/read', link, ''), self.project)
            worker.assert_not_called()
            process('/api/inspect', link, '')
            self.assertEqual(worker.call_args.args[0], self.project)
        with patch('server.monotonic', return_value=float('inf')), self.assertRaisesRegex(ValueError, 'expired'):
            read_draft(link['draft'])

    def test_remote(self) -> None:
        """Both clients use the configured origin and reject plaintext remote logins."""
        with patch.dict('os.environ', MR1_APP_URL='https://app.example:8443/'):
            self.assertEqual(App('test').headers['Origin'], 'https://app.example:8443')
            self.assertEqual(App('test', port=8080).headers['Origin'], 'http://127.0.0.1:8080')
        with self.assertRaisesRegex(ValueError, 'HTTPS'):
            App('test', url='http://app.example:8000')

    def test_invalid(self) -> None:
        """Invalid filenames cannot become editor tabs."""
        with self.assertRaisesRegex(ValueError, 'flat'):
            create_draft({'entry': '../x.py', 'files': {'../x.py': 'pass'}})

    def test_editor_export(self) -> None:
        """The browser can reconstruct a checked export without re-running Python."""
        with patch('server.run', return_value={'log': ''}) as worker:
            process('/api/simulate', {'source': 'export', 'size': 32}, '')
            worker.assert_called_once()
            self.assertEqual(worker.call_args.args[0]['files'], {'scan.seq': 'export'})

    def test_simulate(self) -> None:
        """Reconstruct exactly the inspected export and release the worker slot."""
        scan = {'issues': [], 'adc': [1], 'source': 'export', 'log': 'inspect'}
        with patch('server.run', side_effect=[scan, {'image': 'png', 'log': 'simulate'}]) as worker:
            result = process('/api/simulate', {'draft': create_draft(self.project), 'size': 32}, '')
            self.assertEqual(
                worker.call_args.args[0], {'files': {'scan.seq': 'export'}, 'entry': 'scan.seq', 'size': 32}
            )
            self.assertEqual(result['image'], 'png')
        with (
            patch('server.run', return_value={**scan, 'issues': ['bad timing']}) as worker,
            self.assertRaisesRegex(ValueError, 'Cannot simulate'),
        ):
            process('/api/simulate', self.project, '')
        worker.assert_called_once()
        self.assertFalse(JOBS)

    def test_busy_and_cancel(self) -> None:
        """Even when both slots are taken a client can cancel its own job."""
        from threading import Event

        with patch.dict(JOBS, {'a': Event(), 'b': Event()}):
            with self.assertRaisesRegex(ValueError, 'busy'):
                process('/api/inspect', self.project, '')
            process('/cancel', {'job': 'a'}, '')
            self.assertTrue(JOBS['a'].is_set())
            self.assertFalse(JOBS['b'].is_set())

    def test_client_refresh(self) -> None:
        """Retry an expired session once and preserve worker error messages."""
        import io
        from unittest.mock import Mock

        def response(status: int, data: bytes) -> Mock:
            return Mock(status=status, read=io.BytesIO(data).read, getheader=lambda _: 'session=new; HttpOnly')

        client = App('test', port=8080)
        client.headers['Cookie'] = 'session=old'
        connection = Mock()
        connection.getresponse.side_effect = [
            response(401, b'{}'),
            response(200, b'{"token":"new"}'),
            response(400, b'{"error":"bad timing"}'),
        ]
        with (
            patch.object(client, 'connection', return_value=connection),
            self.assertRaisesRegex(ValueError, 'bad timing'),
        ):
            client.inspect('key')
        login = connection.request.call_args_list[1]
        self.assertNotIn('Cookie', login.kwargs['headers'])
        self.assertEqual(client.headers['X-MR1-Token'], 'new')
