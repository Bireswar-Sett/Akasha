import { Amplify } from 'aws-amplify';

const userPoolId = import.meta.env.VITE_COGNITO_USER_POOL_ID || '';
const clientId = import.meta.env.VITE_COGNITO_CLIENT_ID || '';
const cognitoDomain = import.meta.env.VITE_COGNITO_DOMAIN || '';

const rawRedirects = import.meta.env.VITE_COGNITO_REDIRECT_URLS || '';
const redirectUrls = rawRedirects
  ? rawRedirects.split(',').map(value => value.trim()).filter(Boolean)
  : (typeof window !== 'undefined' ? [window.location.origin, window.location.origin + '/'] : []);

const cognitoConfig = {
  Auth: {
    Cognito: {
      userPoolId,
      userPoolClientId: clientId,
      loginWith: {
        email: true,
        oauth: {
          domain: cognitoDomain,
          scopes: ['openid', 'email', 'profile', 'aws.cognito.signin.user.admin'],
          redirectSignIn: redirectUrls,
          redirectSignOut: redirectUrls,
          responseType: 'code',
        },
      },
      signUpVerificationMethod: 'code',
      userAttributes: {
        email: { required: true },
      },
    },
  },
};

export const isCognitoConfigured = Boolean(userPoolId && clientId && cognitoDomain);

if (isCognitoConfigured) {
  Amplify.configure(cognitoConfig);
} else {
  console.warn(
    '[AKASHA] Cognito is not configured. Set the VITE_COGNITO_* variables before using authentication.'
  );
}

export default cognitoConfig;
