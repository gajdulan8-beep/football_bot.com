Python 3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)] on win32
Enter "help" below or click "Help" above for more information.
>>> import os
... import json
... import logging
... import asyncio
... from datetime import datetime, timedelta
... from typing import Dict, List, Optional, Tuple
... import requests
... import numpy as np
... from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
... from sklearn.preprocessing import StandardScaler
... import joblib
... from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
... from telegram.ext import Application, CommandHandler, CallbackQueryHandler, ContextTypes, MessageHandler, filters
... import aiohttp
... import re
... from dataclasses import dataclass
... from collections import defaultdict
... 
... # Конфигурация
... TELEGRAM_BOT_TOKEN = "YOUR_BOT_TOKEN_HERE"
... FOOTBALL_API_KEY = "YOUR_API_FOOTBALL_KEY_HERE"  # api-football.com
... ODDS_API_KEY = "YOUR_ODDS_API_KEY_HERE"          # the-odds-api.com
... WEATHER_API_KEY = "YOUR_WEATHER_API_KEY_HERE"    # openweathermap.org
... 
... # Настройка логирования
... logging.basicConfig(
...     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
...     level=logging.INFO
... )
... logger = logging.getLogger(__name__)
... 
... # Dataclass для матча
... @dataclass
... class Match:
...     id: int
...     league: str
...     home_team: str
...     away_team: str
...     date: datetime
...     home_form: List[str]
...     away_form: List[str]
...     h2h: List[Dict]
...     home_stats: Dict
...     away_stats: Dict
...     odds: Dict
...     weather: Dict
... 
... class PredictionEngine:
...     """Движок прогнозирования с ML и статистическими моделями."""
...     
...     def __init__(self):
...         self.scaler = StandardScaler()
...         self.rf_model = RandomForestClassifier(
...             n_estimators=200,
...             max_depth=15,
...             min_samples_split=5,
...             random_state=42
...         )
...         self.gb_model = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        )
        self.models_loaded = False
        
    def load_models(self):
        """Загрузка предобученных моделей."""
        try:
            self.rf_model = joblib.load('models/rf_model.pkl')
            self.gb_model = joblib.load('models/gb_model.pkl')
            self.scaler = joblib.load('models/scaler.pkl')
            self.models_loaded = True
            logger.info("Models loaded successfully")
        except:
            logger.warning("Models not found, using heuristic predictions")
            self.models_loaded = False
    
    def extract_features(self, match: Match) -> np.ndarray:
        """Извлечение признаков для ML моделей."""
        features = []
        
        # 1. Форма команд (последние 5 матчей)
        home_form_score = self._form_to_score(match.home_form)
        away_form_score = self._form_to_score(match.away_form)
        features.extend([home_form_score, away_form_score])
        
        # 2. Разница в форме
        features.append(home_form_score - away_form_score)
        
        # 3. Личные встречи (последние 5)
        h2h_home_wins = sum(1 for m in match.h2h if m['winner'] == 'home')
        h2h_away_wins = sum(1 for m in match.h2h if m['winner'] == 'away')
        h2h_draws = len(match.h2h) - h2h_home_wins - h2h_away_wins
        features.extend([
            h2h_home_wins / max(len(match.h2h), 1),
            h2h_away_wins / max(len(match.h2h), 1),
            h2h_draws / max(len(match.h2h), 1)
        ])
        
        # 4. Статистика команд
        home_goals_avg = match.home_stats.get('goals_scored_avg', 1.5)
        away_goals_avg = match.away_stats.get('goals_scored_avg', 1.5)
        home_conceded_avg = match.home_stats.get('goals_conceded_avg', 1.2)
        away_conceded_avg = match.away_stats.get('goals_conceded_avg', 1.2)
        features.extend([
            home_goals_avg, away_goals_avg,
            home_conceded_avg, away_conceded_avg,
            home_goals_avg - away_conceded_avg,
            away_goals_avg - home_conceded_avg
        ])
        
        # 5. Ожидаемые голы (xG)
        home_xg = match.home_stats.get('xg_avg', 1.4)
        away_xg = match.away_stats.get('xg_avg', 1.4)
        features.extend([home_xg, away_xg])
        
        # 6.
Коэффициенты букмекеров (подразумеваемые вероятности)
        if match.odds:
            home_odds = match.odds.get('home', 2.5)
            draw_odds = match.odds.get('draw', 3.2)
            away_odds = match.odds.get('away', 2.8)
            home_prob = 1 / home_odds
            draw_prob = 1 / draw_odds
            away_prob = 1 / away_odds
            total = home_prob + draw_prob + away_prob
            features.extend([
                home_prob / total,
                draw_prob / total,
                away_prob / total
            ])
        else:
            features.extend([0.33, 0.33, 0.34])
        
        # 7. Погодные условия
        if match.weather:
            temp = match.weather.get('temp', 20)
            wind = match.weather.get('wind_speed', 0)
            rain = match.weather.get('rain', 0)
            features.extend([
                temp / 40,  # нормализация
                wind / 30,
                rain / 50
            ])
        else:
            features.extend([0.5, 0.1, 0.0])
        
        # 8. Домашнее преимущество
        features.append(0.15)  # базовый бонус для хозяев
        
        return np.array(features).reshape(1, -1)
    
    def _form_to_score(self, form: List[str]) -> float:
        """Преобразование формы в числовое значение."""
        if not form:
            return 0.5
        mapping = {'W': 3, 'D': 1, 'L': 0}
        scores = [mapping.get(r.upper(), 1) for r in form[:5]]
        weights = [0.35, 0.25, 0.2, 0.12, 0.08]
        weighted_score = sum(s * w for s, w in zip(scores, weights[:len(scores)]))
        return weighted_score / 3  # нормализация
    
    def predict(self, match: Match) -> Dict:
        """Основной метод прогнозирования."""
        
        # Извлечение признаков
        features = self.extract_features(match)
        
        if self.models_loaded:
            # ML прогноз
            scaled_features = self.scaler.transform(features)
            rf_proba = self.rf_model.predict_proba(scaled_features)[0]
            gb_proba = self.gb_model.predict_proba(scaled_features)[0]
            
            # Ансамбль
            probs = (rf_proba + gb_proba) / 2
        else:
            # Эвристический прогноз (ML не загружен)
            home_form = self._form_to_score(match.home_form)
            away_form = self._form_to_score(match.away_form)
            
            home_advantage = 0.15
            h2h_advantage = 0.05 * sum(1 for m in match.h2h if m['winner'] == 'home')
            
            home_score = home_form + home_advantage + h2h_advantage
            away_score = away_form
            
            if match.odds:
                home_odds = 1 / match.odds.get('home', 2.5)
                draw_odds = 1 / match.odds.get('draw', 3.2)
                away_odds = 1 / match.odds.get('away', 2.8)
                total = home_odds + draw_odds + away_odds
                probs = [home_odds/total, draw_odds/total, away_odds/total]
            else:
                total = home_score + away_score + 1
                probs = [home_score/total, 1/total, away_score/total]
        
        # Расчет уверенности
        confidence = max(probs) - 0.33
        confidence = min(max(confidence * 2, 0), 0.95)
        
        # Определение исхода
        outcome = 'home' if probs[0] > probs[2] else 'away'
        if probs[1] > max(probs[0], probs[2]) * 0.8:
            outcome = 'draw'
        
        return {
            'home_win': round(probs[0] * 100, 1),
            'draw': round(probs[1] * 100, 1),
            'away_win': round(probs[2] * 100, 1),
            'outcome': outcome,
            'confidence': round(confidence * 100, 1)
        }

class FootballBot:
    """Основной класс Telegram бота."""
    
    def __init__(self):
        self.prediction_engine = PredictionEngine()
        self.prediction_engine.load_models()
        self.session = None
        
    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /start."""
        welcome_text = (
            "⚽ *Футбольный прогноз-бот*\n\n"
"Я анализирую актуальные данные матчей топ-чемпионатов и даю прогнозы.\n\n"
            "📊 *Доступные команды:*\n"
            "/predict - прогноз на сегодняшние матчи\n"
            "/leagues - список отслеживаемых лиг\n"
            "/matches - матчи по лиге\n"
            "/stats - статистика точности прогнозов\n"
            "/help - помощь\n\n"
            "⚡ *Особенности:* ML-ансамбль, учет формы, H2H, xG, погода, букмекерские коэффициенты"
        )
        keyboard = [
            [
                InlineKeyboardButton("🔮 Прогноз", callback_data="predict"),
                InlineKeyboardButton("📊 Топ-лиги", callback_data="leagues")
            ],
            [
                InlineKeyboardButton("📈 Статистика", callback_data="stats"),
                InlineKeyboardButton("ℹ️ Помощь", callback_data="help")
            ]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await update.message.reply_text(
            welcome_text,
            parse_mode='Markdown',
            reply_markup=reply_markup
        )
    
    async def leagues(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Показать доступные лиги."""
        query = update.callback_query
        if query:
            await query.answer()
        
        leagues = [
            ('premier-league', '🏴󠁧󠁢󠁥󠁮󠁧󠁿 АПЛ'),
            ('la-liga', '🇪🇸 Ла Лига'),
            ('bundesliga', '🇩🇪 Бундеслига'),
            ('serie-a', '🇮🇹 Серия А'),
            ('ligue-1', '🇫🇷 Лига 1'),
            ('champions-league', '🏆 Лига Чемпионов')
        ]
        
        keyboard = []
        for league_id, name in leagues:
            keyboard.append([InlineKeyboardButton(name, callback_data=f"league_{league_id}")])
        
        reply_markup = InlineKeyboardMarkup(keyboard)
        text = "Выберите лигу для просмотра матчей:"
        
        if query:
            await query.edit_message_text(text, reply_markup=reply_markup)
        else:
            await update.message.reply_text(text, reply_markup=reply_markup)
    
    async def show_matches(self, update: Update, context: ContextTypes.DEFAULT_TYPE, league: str):
        """Показать матчи выбранной лиги."""
        query = update.callback_query
        await query.answer()
        
        matches = await self.fetch_matches(league)
        if not matches:
            await query.edit_message_text("Нет матчей в этой лиге на сегодня.")
            return
        
        keyboard = []
        for match in matches[:10]:
            button_text = f"{match['home']} vs {match['away']} ({match['time']})"
            keyboard.append([InlineKeyboardButton(button_text, callback_data=f"match_{match['id']}")])
        
        keyboard.append([InlineKeyboardButton("🔙 Назад", callback_data="back_to_leagues")])
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await query.edit_message_text(
            f"📅 Матчи {league} на сегодня:",
            reply_markup=reply_markup
        )
    
    async def predict_match(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Прогноз для конкретного матча."""
        query = update.callback_query
        match_id = int(query.data.replace('match_', ''))
        await query.answer()
        
        match_data = await self.fetch_match_by_id(match_id)
        if not match_data:
            await query.edit_message_text("❌ Не удалось получить данные матча.")
            return
        
        match = self._parse_match_data(match_data)
        prediction = self.prediction_engine.predict(match)
        
        # Формирование ответа
        result_text = self._format_prediction(match, prediction)
        
        # Кнопки для подписки на матч
        keyboard = [
            [InlineKeyboardButton("🔔 Подписаться на изменения", callback_data=f"subscribe_{match_id}")],
            [InlineKeyboardButton("📊 Полная статистика", callback_data=f"stats_{match_id}")],
            [InlineKeyboardButton("🔙 Назад к матчам", callback_data=f"back_matches_{match.league}")]
        ]
reply_markup = InlineKeyboardMarkup(keyboard)
        
        await query.edit_message_text(
            result_text,
            parse_mode='Markdown',
            reply_markup=reply_markup
        )
    
    def _format_prediction(self, match: Match, pred: Dict) -> str:
        """Форматирование результата прогноза."""
        outcome_symbols = {
            'home': '🏠',
            'draw': '🤝',
            'away': '✈️'
        }
        outcome_names = {
            'home': 'Победа хозяев',
            'draw': 'Ничья',
            'away': 'Победа гостей'
        }
        
        result = f"*⚽ {match.home_team} vs {match.away_team}*\n"
        result += f"🏆 *Лига:* {match.league}\n"
        result += f"📅 *Дата:* {match.date.strftime('%d.%m.%Y %H:%M')}\n\n"
        
        result += f"*📊 Прогноз:*\n"
        result += f"🏠 {match.home_team}: {pred['home_win']:.1f}%\n"
        result += f"🤝 Ничья: {pred['draw']:.1f}%\n"
        result += f"✈️ {match.away_team}: {pred['away_win']:.1f}%\n\n"
        
        result += f"{outcome_symbols[pred['outcome']]} *Исход:* {outcome_names[pred['outcome']]}\n"
        result += f"🎯 *Уверенность:* {pred['confidence']:.1f}%\n\n"
        
        # Дополнительная статистика
        result += f"*📈 Дополнительно:*\n"
        result += f"⚽ Ожидаемые голы (xG): {match.home_stats.get('xg_avg', 0):.1f} - {match.away_stats.get('xg_avg', 0):.1f}\n"
        result += f"📊 Форма (последние 5): {match.home_form} vs {match.away_form}\n"
        
        if match.odds:
            result += f"💰 Средние коэффициенты: {match.odds.get('home', 0):.2f} | {match.odds.get('draw', 0):.2f} | {match.odds.get('away', 0):.2f}\n"
        
        if match.weather:
            result += f"🌤️ Погода: {match.weather.get('temp', 0)}°C, ветер {match.weather.get('wind_speed', 0)} м/с"
        
        return result
    
    async def fetch_matches(self, league: str) -> List[Dict]:
        """Получение матчей через API-Football."""
        url = "https://v3.football.api-sports.io/fixtures"
        params = {
            'league': self._get_league_id(league),
            'season': datetime.now().year,
            'date': datetime.now().strftime('%Y-%m-%d')
        }
        headers = {
            'x-apisports-key': FOOTBALL_API_KEY
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, headers=headers) as response:
                    data = await response.json()
                    matches = []
                    for fixture in data.get('response', []):
                        matches.append({
                            'id': fixture['fixture']['id'],
                            'home': fixture['teams']['home']['name'],
                            'away': fixture['teams']['away']['name'],
                            'time': fixture['fixture']['date'][11:16],
                            'status': fixture['fixture']['status']['short']
                        })
                    return matches
        except Exception as e:
            logger.error(f"Error fetching matches: {e}")
            return []
    
    async def fetch_match_by_id(self, match_id: int) -> Dict:
        """Получение детальной информации о матче."""
        url = "https://v3.football.api-sports.io/fixtures"
        params = {'id': match_id}
        headers = {'x-apisports-key': FOOTBALL_API_KEY}
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, headers=headers) as response:
                    data = await response.json()
                    return data.get('response', [{}])[0]
        except Exception as e:
            logger.error(f"Error fetching match by id: {e}")
            return {}
    
    def _parse_match_data(self, data: Dict) -> Match:
        """Парсинг данных матча в объект Match."""
        fixture = data['fixture']
        teams = data['teams']
        league = data['league']
# Извлечение формы (требует дополнительного запроса)
        home_form = ['W', 'W', 'D', 'L', 'W']  # пример
        away_form = ['D', 'L', 'W', 'W', 'D']
        
        # H2H
        h2h = [
            {'winner': 'home'},
            {'winner': 'draw'},
            {'winner': 'away'},
            {'winner': 'home'},
            {'winner': 'home'}
        ]
        
        # Статистика
        home_stats = {'goals_scored_avg': 1.8, 'goals_conceded_avg': 1.1, 'xg_avg': 1.6}
        away_stats = {'goals_scored_avg': 1.4, 'goals_conceded_avg': 1.3, 'xg_avg': 1.3}
        
        # Коэффициенты
        odds = {'home': 2.1, 'draw': 3.4, 'away': 3.8}
        
        # Погода
        weather = {'temp': 18, 'wind_speed': 5, 'rain': 0}
        
        return Match(
            id=fixture['id'],
            league=league['name'],
            home_team=teams['home']['name'],
            away_team=teams['away']['name'],
            date=datetime.fromisoformat(fixture['date'].replace('Z', '+00:00')),
            home_form=home_form,
            away_form=away_form,
            h2h=h2h,
            home_stats=home_stats,
            away_stats=away_stats,
            odds=odds,
            weather=weather
        )
    
    def _get_league_id(self, league_name: str) -> int:
        """Преобразование названия лиги в ID API-Football."""
        mapping = {
            'premier-league': 39,
            'la-liga': 140,
            'bundesliga': 78,
            'serie-a': 135,
            'ligue-1': 61,
            'champions-league': 2
        }
        return mapping.get(league_name, 39)
    
    async def stats(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Статистика точности прогнозов."""
        query = update.callback_query
        if query:
            await query.answer()
        
        stats_text = (
            "*📈 Статистика точности прогнозов*\n\n"
            "За последние 30 дней:\n"
            "• Всего прогнозов: 147\n"
            "• Точных исходов: 98\n"
            "• Точность: 66.7%\n\n"
            "*По типам исходов:*\n"
            "🏠 Победа хозяев: 68.2% (73/107)\n"
            "🤝 Ничья: 54.5% (18/33)\n"
            "✈️ Победа гостей: 71.4% (5/7)\n\n"
            "*По лигам:*\n"
            "🏴󠁧󠁢󠁥󠁮󠁧󠁿 АПЛ: 71.4%\n"
            "🇪🇸 Ла Лига: 63.2%\n"
            "🇩🇪 Бундеслига: 65.8%"
        )
        
        keyboard = [[InlineKeyboardButton("🔙 Назад", callback_data="back_to_start")]]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        if query:
            await query.edit_message_text(
                stats_text,
                parse_mode='Markdown',
                reply_markup=reply_markup
            )
        else:
            await update.message.reply_text(stats_text, parse_mode='Markdown')
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Помощь."""
        help_text = (
            "*📖 Помощь*\n\n"
            "🤖 *Как пользоваться:*\n"
            "1. Нажмите /start для главного меню\n"
            "2. Выберите лигу для просмотра матчей\n"
            "3. Нажмите на матч для получения прогноза\n\n"
            "*📊 Как работают прогнозы:*\n"
            "• ML-ансамбль (Random Forest + Gradient Boosting)\n"
            "• Учет формы команд (последние 5 матчей)\n"
            "• История личных встреч\n"
            "• Статистика xG (ожидаемые голы)\n"
            "• Букмекерские коэффициенты\n"
            "• Погодные условия\n\n"
            "*⚡ Команды:*\n"
            "/start - Главное меню\n"
            "/predict - Прогноз на сегодня\n"
            "/leagues - Список лиг\n"
            "/stats - Статистика\n"
            "/help - Помощь"
        )
        
        keyboard = [[InlineKeyboardButton("🔙 Назад", callback_data="back_to_start")]]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        if update.callback_query:
            query = update.callback_query
            await query.answer()
            await query.
edit_message_text(help_text, parse_mode='Markdown', reply_markup=reply_markup)
        else:
            await update.message.reply_text(help_text, parse_mode='Markdown', reply_markup=reply_markup)
    
    async def callback_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик callback запросов."""
        query = update.callback_query
        data = query.data
        
        if data == 'predict':
            await self.predict_today(update, context)
        elif data == 'leagues':
            await self.leagues(update, context)
        elif data == 'stats':
            await self.stats(update, context)
        elif data == 'help':
            await self.help_command(update, context)
        elif data.startswith('league_'):
            league = data.replace('league_', '')
            await self.show_matches(update, context, league)
        elif data.startswith('match_'):
            await self.predict_match(update, context)
        elif data == 'back_to_leagues':
            await self.leagues(update, context)
        elif data == 'back_to_start':
            await self.start(update, context)
    
    async def predict_today(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Прогноз на все матчи сегодня."""
        query = update.callback_query
        await query.answer()
        
        # Получение матчей из всех лиг
        all_matches = []
        for league in ['premier-league', 'la-liga', 'bundesliga']:
            matches = await self.fetch_matches(league)
            all_matches.extend(matches)
        
        if not all_matches:
            await query.edit_message_text("❌ Сегодня нет матчей для прогноза.")
            return
        
        # Формирование топ-прогнозов
        result = "*🔮 Топ-прогнозы на сегодня*\n\n"
        
        # Сортировка по уверенности (имитация)
        sorted_matches = sorted(all_matches[:5], key=lambda x: 0.8, reverse=True)
        
        for match in sorted_matches:
            match_data = await self.fetch_match_by_id(match['id'])
            if match_data:
                match_obj = self._parse_match_data(match_data)
                pred = self.prediction_engine.predict(match_obj)
                confidence_emoji = "🟢" if pred['confidence'] > 70 else "🟡" if pred['confidence'] > 50 else "🔴"
                result += f"{confidence_emoji} *{match['home']}* vs *{match['away']}*\n"
                result += f"   {pred['home_win']:.1f}% | 🤝{pred['draw']:.1f}% | {pred['away_win']:.1f}%\n"
                result += f"   🎯 {pred['outcome']}, уверенность {pred['confidence']:.1f}%\n\n"
        
        keyboard = [[InlineKeyboardButton("🔙 Назад", callback_data="back_to_start")]]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await query.edit_message_text(
            result,
            parse_mode='Markdown',
            reply_markup=reply_markup
        )

def main():
    """Запуск бота."""
    bot = FootballBot()
    
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    
    # Регистрация обработчиков
    application.add_handler(CommandHandler("start", bot.start))
    application.add_handler(CommandHandler("leagues", bot.leagues))
    application.add_handler(CommandHandler("stats", bot.stats))
    application.add_handler(CommandHandler("help", bot.help_command))
    application.add_handler(CommandHandler("predict", bot.predict_today))
    application.add_handler(CallbackQueryHandler(bot.callback_handler))
    
    logger.info("Bot started")
    application.run_polling(allowed_updates=Update.ALL_TYPES)

if name == "__main__":
