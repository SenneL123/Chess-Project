import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import chess
import chess.engine
import io
import random

# Import your CNN model
from fiveaichess.utilities.cnn import CNNNeuralNet

class ChessTrainer:
    def __init__(self):
        self.model = CNNNeuralNet()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Loss function and optimizer
        self.criterion = nn.MSELoss()  # Mean Squared Error for value prediction
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
    
    def get_stockfish_engine(self):
        """Initialize Stockfish engine"""
        try:
            engine = chess.engine.SimpleEngine.popen_uci("stockfish")
            return engine
        except FileNotFoundError:
            print("Stockfish not found! Please install it first.")
            return None
    
    def fen_to_board_tensor(self, board):
        """Convert FEN to board representation tensor"""
        # Convert board to 18-channel input (6 piece types × 2 colors + empty)
        channels = []
        for square in range(64):
            piece = board.piece_at(square)
            if piece is None:
                channel_values = [0] * 18
            else:
                # Encode piece type and color
                piece_type_idx = piece.piece_type - 1  # 0-5 for pawn to king
                color_offset = 6 if piece.color == chess.BLACK else 0
                
                channel_values = [0] * 18
                channel_values[piece_type_idx + color_offset] = 1
            
            channels.append(channel_values)
        
        return torch.tensor(channels, dtype=torch.float32).unsqueeze(0).to(self.device)
    
    def get_training_data(self, fen_list, stockfish_engine):
        """Get training data from FEN positions"""
        inputs = []
        targets = []
        
        for fen in fen_list:
            board = chess.Board(fen)
            
            # Get neural network prediction
            with torch.no_grad():
                board_tensor = self.fen_to_board_tensor(board)
                nn_value = self.model(board_tensor).item()
            
            inputs.append(board_tensor.cpu().numpy())
            
            # Get Stockfish evaluation
            try:
                result = stockfish_engine.play(
                    fen, 
                    chess.engine.Limit(time=0.1, depth=15)
                )
                sf_value = result.info.get('score', 0) / 100.0  # Convert to centipawns
                
                # Normalize Stockfish value to [-1, 1] range like neural network output
                if abs(sf_value) > 200:  # Mate conversion
                    sf_normalized = torch.tensor(1.0 if sf_value > 0 else -1.0).to(self.device)
                else:
                    sf_normalized = torch.tensor(max(-1, min(1, sf_value / 1000))).to(self.device)
                
                targets.append(sf_normalized.cpu().numpy())
            except Exception as e:
                print(f"Error evaluating position {fen[:20]}...: {e}")
                continue
        
        return inputs, targets
    
    def train_on_sets(self, first_10_positions, last_10_positions):
        """Train on first 10 and last 10 positions separately"""
        
        print("=" * 60)
        print("TRAINING NEURAL NETWORK WITH STOCKFISH")
        print("=" * 60)
        
        # Initialize Stockfish
        engine = self.get_stockfish_engine()
        if not engine:
            return
        
        try:
            # Process first 10 positions
            print("\nProcessing FIRST 10 positions...")
            inputs_first, targets_first = self.get_training_data(
                first_10_positions, engine
            )
            
            if len(inputs_first) < 2:
                print("Not enough training data from first 10 positions!")
                return
            
            # Process last 10 positions  
            print("\nProcessing LAST 10 positions...")
            inputs_last, targets_last = self.get_training_data(
                last_10_positions, engine
            )
            
            if len(inputs_last) < 2:
                print("Not enough training data from last 10 positions!")
                return
            
            # Create datasets
            dataset_first = TensorDataset(
                torch.tensor(inputs_first),
                torch.tensor(targets_first)
            )
            dataset_last = TensorDataset(
                torch.tensor(inputs_last),
                torch.tensor(targets_last)
            )
            
            # Split into train/val sets (80/20)
            split_idx = int(len(dataset_first) * 0.8)
            train_first, val_first = torch.utils.data.random_split(
                dataset_first, [split_idx, len(dataset_first) - split_idx]
            )
            
            split_idx_last = int(len(dataset_last) * 0.8)
            train_last, val_last = torch.utils.data.random_split(
                dataset_last, [split_idx_last, len(dataset_last) - split_idx_last]
            )
            
            # Create dataloaders
            loader_first = DataLoader(train_first, batch_size=1, shuffle=True)
            loader_val_first = DataLoader(val_first, batch_size=1, shuffle=False)
            loader_last = DataLoader(train_last, batch_size=1, shuffle=True)
            loader_val_last = DataLoader(val_last, batch_size=1, shuffle=False)
            
            # Training loop for first 10 positions
            print("\n" + "=" * 60)
            print("TRAINING ON FIRST 10 POSITIONS")
            print("=" * 60)
            
            self.model.train()
            epochs_first = 50
            for epoch in range(epochs_first):
                total_loss = 0
                for inputs, targets in loader_first:
                    self.optimizer.zero_grad()
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                    loss.backward()
                    self.optimizer.step()
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(loader_first)
                print(f"Epoch {epoch+1}/{epochs_first} - Loss: {avg_loss:.6f}")
            
            # Training loop for last 10 positions
            print("\n" + "=" * 60)
            print("TRAINING ON LAST 10 POSITIONS")
            print("=" * 60)
            
            self.model.train()
            epochs_last = 50
            for epoch in range(epochs_last):
                total_loss = 0
                for inputs, targets in loader_last:
                    self.optimizer.zero_grad()
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                    loss.backward()
                    self.optimizer.step()
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(loader_last)
                print(f"Epoch {epoch+1}/{epochs_last} - Loss: {avg_loss:.6f}")
            
            # Evaluate on validation sets
            print("\n" + "=" * 60)
            print("EVALUATION")
            print("=" * 60)
            
            self.model.eval()
            with torch.no_grad():
                val_loss_first = 0
                for inputs, targets in loader_val_first:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                    val_loss_first += loss.item()
                
                print(f"First 10 positions - Validation Loss: {val_loss_first / len(loader_val_first):.6f}")
                
                val_loss_last = 0
                for inputs, targets in loader_val_last:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                    val_loss_last += loss.item()
                
                print(f"Last 10 positions - Validation Loss: {val_loss_last / len(loader_val_last):.6f}")
            
            # Compare predictions with Stockfish for first position
            if inputs_first and inputs_last:
                print("\n" + "=" * 60)
                print("COMPARISON EXAMPLE")
                print("=" * 60)
                
                board_tensor = torch.tensor(inputs_first[0]).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    nn_pred = self.model(board_tensor).item()
                
                # Get Stockfish evaluation for same position
                sf_score = engine.play(
                    first_10_positions[0],
                    chess.engine.Limit(time=0.5, depth=15)
                ).info.get('score', 0)
                if isinstance(sf_score, chess.engine.PovScore):
                    sf_score = sf_score.white().score(mate_score=100000) or 0
                sf_eval = sf_score / 100.0
                
                print(f"Neural Network Prediction: {nn_pred:.4f}")
                print(f"Stockfish Evaluation:      {sf_eval/1000:.4f} (normalized)")
                print(f"Difference:               {abs(nn_pred - sf_eval/1000):.6f}")
                
        finally:
            engine.quit()

def main():
    trainer = ChessTrainer()
    
    # Get PGN data (you can modify this to use your own games)
    from interface.scripts.train_neural_network import ChessDataDownloader
    
    downloader = ChessDataDownloader()
    pgn = downloader.get_random_games(player_username="DrNykterstein", limit=10)
    
    if not pgn:
        print("Failed to download PGN data!")
        return
    
    # Extract positions from first 10 and last 10 moves
    positions = downloader.get_training_positions(pgn)
    
    if len(positions) < 20:
        print(f"Need at least 20 positions, got {len(positions)}")
        return
    
    # Split into first 10 and last 10
    first_10 = positions[:10]
    last_10 = positions[-10:]
    
    print(f"\nFirst 10 positions:")
    for i, pos in enumerate(first_10):
        print(f"  {i+1}. {pos['fen'][:50]}...")
    
    print(f"\nLast 10 positions:")
    for i, pos in enumerate(last_10):
        print(f"  {len(last_10)-i}. {pos['fen'][:50]}...")
    
    # Train the model
    trainer.train_on_sets(first_10, last_10)

if __name__ == "__main__":
    main()
