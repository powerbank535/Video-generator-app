from flask import Flask, render_template, request, jsonify, send_from_directory
import uuid
import time
import os
from datetime import datetime
import replicate

app = Flask(__name__)

# In-memory storage for prediction status (in production, use a database)
predictions = {}

# Set Replicate API token
replicate_token = os.getenv('REPLICATE_API_TOKEN')
if replicate_token:
    os.environ['REPLICATE_API_TOKEN'] = replicate_token

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/generate-video', methods=['POST'])
def generate_video():
    try:
        data = request.get_json()
        prompt = data.get('prompt', '').strip()
        
        if not prompt:
            return jsonify({'error': 'Prompt is required'}), 400
        
        # Generate a unique prediction ID for tracking
        prediction_id = str(uuid.uuid4())
        
        # Start video generation with Replicate API
        try:
            # Use minimax/video-01 model for high quality video generation
            prediction = replicate.predictions.create(
                model="minimax/video-01",
                input={
                    "prompt": prompt
                }
            )
            
            # Store prediction with Replicate prediction info
            predictions[prediction_id] = {
                'status': prediction.status,
                'prompt': prompt,
                'created_at': datetime.now(),
                'video_url': None,
                'replicate_prediction_id': prediction.id
            }
            
            return jsonify({
                'prediction_id': prediction_id,
                'status': prediction.status
            })
            
        except Exception as replicate_error:
            return jsonify({'error': f'Failed to start video generation: {str(replicate_error)}'}), 500
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get-video-status')
def get_video_status():
    try:
        prediction_id = request.args.get('prediction_id')
        
        if not prediction_id:
            return jsonify({'error': 'prediction_id is required'}), 400
        
        if prediction_id not in predictions:
            return jsonify({'error': 'Prediction not found'}), 404
        
        stored_prediction = predictions[prediction_id]
        replicate_prediction_id = stored_prediction['replicate_prediction_id']
        
        # Get updated status from Replicate
        try:
            prediction = replicate.predictions.get(replicate_prediction_id)
            
            # Update stored prediction with latest status
            stored_prediction['status'] = prediction.status
            
            # If completed successfully, get the video URL
            if prediction.status == 'succeeded' and prediction.output:
                # Handle minimax/video-01 output format
                if hasattr(prediction.output, 'url'):
                    stored_prediction['video_url'] = prediction.output.url()
                elif isinstance(prediction.output, str):
                    stored_prediction['video_url'] = prediction.output
                elif isinstance(prediction.output, list) and len(prediction.output) > 0:
                    # Some models return a list of outputs
                    output = prediction.output[0]
                    if hasattr(output, 'url'):
                        stored_prediction['video_url'] = output.url()
                    elif isinstance(output, str):
                        stored_prediction['video_url'] = output
            
            return jsonify({
                'status': stored_prediction['status'],
                'video_url': stored_prediction.get('video_url')
            })
            
        except Exception as replicate_error:
            return jsonify({'error': f'Failed to get prediction status: {str(replicate_error)}'}), 500
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'predictions_count': len(predictions)})

if __name__ == '__main__':
    # Configure for Replit environment
    app.run(host='0.0.0.0', port=5000, debug=True)