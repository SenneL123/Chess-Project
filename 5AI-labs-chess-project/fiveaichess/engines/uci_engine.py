
import chess
from typing import Any

from fiveaichess.agents.agent import Agent


class UCIEngine:

    option_definitions: dict[str, dict[str, Any]] = {}

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.options = {}

    def run(self):
        board = chess.Board()

        # Continu commands ontvangen en verwerken
        while True:
            command = input().strip()

            if not command:
                continue

            input_val = command.split()

            match input_val:

                case ['uci']:
                    print(f'id name {self.agent.name}', flush=True)
                    print(f'id author {self.agent.author}', flush=True)
                    self.declare_options()
                    print('uciok', flush=True)

                case ['setoption', 'name', name]:
                    if name in self.option_definitions:
                        definition = self.option_definitions[name]

                        match definition['type']:
                            case 'button':
                                self.options[name] = True
                            case _:
                                self.options[name] = definition['default']

                case ['setoption', 'name', name, 'value', value]:
                    if name in self.option_definitions:
                        definition = self.option_definitions[name]

                        match definition['type']:
                            case 'spin':
                                value = int(value)
                            case 'check':
                                value = value == 'true'
                            case 'string':
                                pass
                            case 'combo':
                                pass

                    self.options[name] = value

                case ['isready']:
                    print('readyok', flush=True)

                case ['ucinewgame']:
                    board = chess.Board()

                case ['position', 'startpos']:
                    board = chess.Board()

                case ['position', 'startpos', 'moves', *moves]:
                    board = chess.Board()

                    for move in moves:
                        board.push_uci(move)

                case ['position', 'fen', *args] if 'moves' in args:
                    index = args.index('moves')

                    fen = ' '.join(args[:index])
                    moves = args[index + 1:]

                    board = chess.Board(fen)

                    for move in moves:
                        board.push_uci(move)

                case ['position', 'fen', *fen]:
                    board = chess.Board(' '.join(fen))

                case ['go', *args]:
                    known_keys = {
                        'wtime',
                        'btime',
                        'winc',
                        'binc',
                        'movestogo',
                        'depth',
                        'nodes',
                        'mate',
                        'movetime'
                    }

                    constraints = {}
                    i = 0

                    while i < len(args):
                        if args[i] in known_keys and i + 1 < len(args):
                            constraints[args[i]] = int(args[i + 1])
                            i += 2
                        else:
                            i += 1

                    move = self.agent.calculate_move(board, constraints)

                    print(f'bestmove {move}', flush=True)

                case ['stop']:
                    # De huidige zoekopdracht wordt voorlopig
                    # niet onderbroken.
                    pass

                case ['quit']:
                    break

    def declare_options(self):
        for o_name, definition in self.option_definitions.items():
            o_type = definition['type']

            declaration = f"option name {o_name} type {o_type}"

            if 'default' in definition:
                o_default = definition['default']
                declaration += f" default {o_default}"

            match o_type:
                case 'spin':
                    o_min = definition['min']
                    o_max = definition['max']
                    declaration += f" min {o_min} max {o_max}"

                case 'check':
                    pass

                case 'string':
                    pass

                case 'combo':
                    o_vars = definition['vars']

                    for o_var in o_vars.split(' '):
                        declaration += f" var {o_var}"

                case 'button':
                    pass

            print(declaration, flush=True)
