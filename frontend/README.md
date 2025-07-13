# Player Re-Identification System - Frontend

A modern Streamlit-based web interface for the Player Re-Identification System.

## 🚀 Features

- **📹 Video Upload & Processing**: Easy video upload with processing options
- **📊 Real-time Results**: Live visualization of processing results and metrics
- **🎯 Interactive Dashboard**: Beautiful dashboard with system overview
- **⚙️ Configuration Management**: Easy configuration editing through the UI
- **📈 Performance Analytics**: Comprehensive metrics and visualization

## 📋 Requirements

- Python 3.8+
- Streamlit
- Pandas
- Plotly
- PyYAML
- NumPy

## 🛠️ Installation

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Or install frontend-specific packages**:
   ```bash
   pip install streamlit pandas plotly pyyaml numpy
   ```

## 🎮 Usage

### Quick Start

1. **Launch the frontend**:
   ```bash
   python run_frontend.py
   ```

2. **Or run directly with Streamlit**:
   ```bash
   streamlit run frontend/streamlit_app.py
   ```

3. **Open your browser** and go to: `http://localhost:8501`

### Navigation

The frontend has 4 main sections:

1. **🏠 Dashboard**: System overview and quick start guide
2. **📹 Process Video**: Upload and process videos
3. **📊 View Results**: Analyze processing results and metrics
4. **⚙️ Settings**: Configure system parameters

## 📁 File Structure

```
frontend/
├── streamlit_app.py      # Main Streamlit application
├── app.py               # Advanced version (if needed)
└── README.md           # This file

run_frontend.py         # Frontend launcher script
```

## 🎨 Customization

### Styling

The frontend uses custom CSS for styling. You can modify the styles in the `st.markdown()` section at the top of `streamlit_app.py`.

### Adding New Features

1. **New Pages**: Add new page functions and update the navigation in `main()`
2. **New Visualizations**: Use Plotly for interactive charts
3. **New Metrics**: Extend the results analysis section

## 🔧 Configuration

The frontend automatically detects and loads configuration from:
- `configs/player_reid.yaml` (main config)
- `experiments/metrics.csv` (results)
- `experiments/summary_comprehensive_mot_metrics.csv` (detailed metrics)

## 📊 Data Visualization

The frontend provides several visualization types:

- **Correlation Heatmaps**: Show relationships between metrics
- **Performance Trends**: Track metrics over time
- **Annotated Frames**: Display processing results
- **Interactive Tables**: Sortable and filterable data

## 🐛 Troubleshooting

### Common Issues

1. **Port already in use**:
   ```bash
   streamlit run frontend/streamlit_app.py --server.port 8502
   ```

2. **Missing dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configuration not found**:
   - Ensure `configs/player_reid.yaml` exists
   - Check file permissions

### Debug Mode

Run with debug information:
```bash
streamlit run frontend/streamlit_app.py --logger.level debug
```

## 🤝 Contributing

To add new features to the frontend:

1. **Fork the repository**
2. **Create a feature branch**
3. **Add your changes**
4. **Test thoroughly**
5. **Submit a pull request**

## 📝 License

This frontend is part of the Player Re-Identification System and follows the same license terms.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the main project documentation
3. Open an issue on GitHub 